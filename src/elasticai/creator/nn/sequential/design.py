from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial, reduce
from inspect import signature
from itertools import chain
from pathlib import Path
from typing import cast

from elasticai.creator.file_generation.on_disk_path import OnDiskFile, OnDiskPath
from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.file_generation.template import (
    InProjectTemplate,
    module_to_package,
)
from elasticai.creator.vhdl.auto_wire_protocols.autowiring import (
    AutoWirer,
    DataFlowNode,
)
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.code_generation.code_abstractions import (
    create_connections_using_to_from_pairs,
    create_instance,
    create_signal_definitions,
)
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.design.ports import Port

from . import verilog_top


class Sequential(Design):
    def __init__(
        self,
        sub_designs: list[Design],
        *,
        name: str,
    ) -> None:
        super().__init__(name)
        self._subdesigns = sub_designs
        self._connections: dict[tuple[str, str], tuple[str, str]] = (
            self._build_connections_map()
        )
        self._port = self._build_port()
        self._library_name_for_instances = "work"
        self._architecture_name_for_instances = "rtl"

    def _qualified_signal_name(self, instance: str, signal: str) -> str:
        return f"{instance}_{signal}"

    def _build_port(self) -> Port:
        def get_designs_by_name(name: str) -> list[Design]:
            return [d for d in self._subdesigns if d.name == name]

        def connected_to_self_source(
            dst_source: tuple[tuple[str, str], tuple[str, str]], self_source_name: str
        ) -> bool:
            return dst_source[1] == (self.name, self_source_name)

        def connected_to_self_dst(dst_source, self_dst_name):
            return dst_source[0] == (self.name, self_dst_name)

        def dst_design_name(dst_source):
            return dst_source[0][0]

        def source_design_name(
            dst_source: tuple[tuple[str, str], tuple[str, str]],
        ) -> str:
            return dst_source[1][0]

        def get_connected_designs(get_name, is_connected) -> list[Design]:
            return reduce(
                lambda a, b: a + b,
                map(
                    get_designs_by_name,
                    map(
                        get_name,
                        filter(is_connected, self._connections.items()),
                    ),
                ),
                [],
            )

        width = {k: 1 for k in ("x", "y_address", "x_address", "y")}
        dst_keys = ("y", "x_address")
        source_keys = ("x", "y_address")

        for key in dst_keys:
            connected = partial(connected_to_self_dst, self_dst_name=key)
            for d in get_connected_designs(source_design_name, connected):
                width[key] = d.port[key].width

        for key in source_keys:
            connected = partial(connected_to_self_source, self_source_name=key)
            for d in get_connected_designs(dst_design_name, connected):
                width[key] = d.port[key].width

        return create_port(
            x_width=width["x"],
            y_width=width["y"],
            x_address_width=width["x_address"],
            y_address_width=width["y_address"],
        )

    @property
    def port(self) -> Port:
        return self._port

    def _save_subdesigns(self, destination: SavablePath) -> None:
        for design in self._subdesigns:
            subpath = destination.create_subpath(design.name)
            if "take_vhdl" in signature(design.save_to).parameters:
                design.save_to(destination=subpath, take_vhdl=True)
            else:
                design.save_to(destination=subpath)

    def _save_verilog_subdesigns(
        self,
        destination: Path,
        shared_destination: Path,
        use_bram: bool = False,
        use_lut_mult: bool | None = None,
        num_mult: int | None = None,
    ) -> None:
        for design in self._subdesigns:
            parameters = signature(design.save_to).parameters
            if "take_vhdl" not in parameters:
                raise NotImplementedError(
                    f"{type(design).__name__} has no Verilog export"
                )
            save_to = cast(Callable[..., None], design.save_to)
            options: dict[str, Path | bool | str | int] = {}
            if "shared_destination" in parameters:
                options["shared_destination"] = shared_destination
            if use_bram and "use_bram" in parameters:
                options["use_bram"] = True
            if use_lut_mult is not None and "use_lut_mult" in parameters:
                options["use_lut_mult"] = use_lut_mult
            if num_mult is not None and "num_mult" in parameters:
                options["num_mult"] = num_mult
            save_to(destination=destination / design.name, take_vhdl=False, **options)

    def _instance_names(self) -> list[str]:
        return [f"i_{design.name}" for design in self._subdesigns]

    def _build_connections_map(self) -> dict[tuple[str, str], tuple[str, str]]:
        named_ports = [(d.name, d.port) for d in self._subdesigns]
        nodes = [
            DataFlowNode(
                name=n[0],
                dsts=tuple(s.name for s in n[1].incoming),
                sources=tuple(s.name for s in n[1].outgoing),
            )
            for n in named_ports
        ]
        top = DataFlowNode.top(self.name)
        autowirer = AutoWirer()
        autowirer.wire(top, graph=nodes)
        return autowirer.connections()

    def _generate_connections_code(self) -> list[str]:
        def generate_name(node_name: str, signal_name: str) -> str:
            if node_name == self.name:
                return signal_name
            else:
                return "_".join(("i", node_name, signal_name))

        map = {
            generate_name(*k): generate_name(*v) for k, v in self._connections.items()
        }

        lines = create_connections_using_to_from_pairs(map)
        lines = list(sorted(lines))
        return lines

    def _instance_name_and_design_pairs(self):
        yield from zip(self._instance_names(), self._subdesigns)

    def _generate_instantiations(self) -> list[str]:
        instantiations: list[str] = list()
        for instance, design in self._instance_name_and_design_pairs():
            signal_map = {
                signal.name: self._qualified_signal_name(instance, signal.name)
                for signal in design.port
            }
            instantiations.extend(
                create_instance(
                    name=instance,
                    entity=design.name,
                    library=self._library_name_for_instances,
                    architecture=self._architecture_name_for_instances,
                    signal_mapping=signal_map,
                )
            )
        return instantiations

    def _generate_signal_definitions(self) -> list[str]:
        return sorted(
            chain.from_iterable(
                create_signal_definitions(f"{instance_id}_", instance.port.signals)
                for instance_id, instance in self._instance_name_and_design_pairs()
            )
        )

    @property
    def _x_address_width(self) -> int:
        return self.port["x_address"].width

    @property
    def _y_address_width(self) -> int:
        return self.port["y_address"].width

    @property
    def _x_width(self) -> int:
        return self.port["x"].width

    @property
    def _y_width(self) -> int:
        return self.port["y"].width

    def save_to(
        self,
        destination: SavablePath | Path,
        take_vhdl: bool = True,
        shared_destination: Path | None = None,
        use_bram: bool = False,
        use_lut_mult: bool | None = None,
        num_mult: int | None = None,
    ) -> None:
        """Writes the design of all layers and the file which connects them.

        :param shared_destination: Verilog only, folder for the modules which
            several layers use (default: destination / "shared")
        :param use_bram: Verilog only, the layers which can keep their parameters
            in a BRAM (Linear) do so instead of a ROM of logic cells
        :param use_lut_mult: Verilog only, multipliers in logic cells (True) or in DSP
            slices (False) for the layers with a multiplier (Linear, Conv1d, Softmax),
            default: the one of the layer
        :param num_mult: Verilog only, number of parallel multipliers of the layers which have
            the option (Linear, Conv1d), default: the one of the layer
        """
        if take_vhdl:
            if isinstance(destination, Path):
                destination = OnDiskPath(
                    destination.name, parent=destination.parent.as_posix()
                )
            self._save_vhdl(destination)
        else:
            if not isinstance(destination, Path):
                raise TypeError("The Verilog export needs a pathlib.Path")
            self._save_verilog(
                destination,
                shared_destination or destination / "shared",
                use_bram,
                use_lut_mult,
                num_mult,
            )

    def _save_vhdl(self, destination: SavablePath) -> None:
        self._save_subdesigns(destination)
        network_template = InProjectTemplate(
            package=module_to_package(self.__module__),
            file_name="network.tpl.vhd",
            parameters=dict(
                layer_connections=self._generate_connections_code(),
                layer_instantiations=self._generate_instantiations(),
                signal_definitions=self._generate_signal_definitions(),
                x_address_width=str(self._x_address_width),
                y_address_width=str(self._y_address_width),
                x_width=str(self._x_width),
                y_width=str(self._y_width),
                layer_name=self.name,
            ),
        )
        destination.create_subpath(self.name).as_file(".vhd").write(network_template)

    def _save_verilog(
        self,
        destination: Path,
        shared_destination: Path,
        use_bram: bool = False,
        use_lut_mult: bool | None = None,
        num_mult: int | None = None,
    ) -> None:
        self._save_verilog_subdesigns(
            destination, shared_destination, use_bram, use_lut_mult, num_mult
        )
        feature_layers = list(self._layers_with_feature_num())
        if not feature_layers:
            raise NotImplementedError(
                "The Verilog top-level needs a linear, convolution or pooling layer "
                "for its sizes"
            )
        size_input = getattr(feature_layers[0], "in_feature_num")
        size_output = getattr(feature_layers[-1], "out_feature_num")
        layers = self._verilog_layers(destination, size_input * self._x_width)
        width_out = layers[-1].width(layers[-1].output_port)
        if width_out != size_output * self._y_width:
            raise ValueError(
                f"The last layer provides {width_out} bits, but DATA_OUT has "
                f"{size_output * self._y_width} bits"
            )
        template = InProjectTemplate(
            package=module_to_package(self.__module__),
            file_name="network.tpl.v",
            parameters=dict(
                bitwidth_in=str(self._x_width),
                bitwidth_out=str(self._y_width),
                size_input=str(size_input),
                size_output=str(size_output),
                layer_name=self.name.upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                signal_definitions=verilog_top.create_signal_definitions(layers),
                layer_connections=verilog_top.create_assignments(layers),
                layer_instantiations=verilog_top.create_instantiations(layers),
            ),
        )
        OnDiskFile((destination / f"{self.name}.v").as_posix()).write(template)

    def _verilog_layers(
        self, destination: Path, width_in: int
    ) -> list[verilog_top.VerilogLayer]:
        return verilog_top.plan_layers(
            [
                (
                    f"i_{design.name}",
                    verilog_top.find_top_module(destination / design.name),
                )
                for design in self._subdesigns
            ],
            width_in,
        )

    def _layers_with_feature_num(self) -> Iterator[Design]:
        for design in self._subdesigns:
            if isinstance(design, Sequential):
                yield from design._layers_with_feature_num()
            elif hasattr(design, "in_feature_num"):
                yield design
