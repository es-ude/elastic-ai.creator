from pathlib import Path

from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.file_generation.template import InProjectTemplate
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.code_generation.addressable import calculate_address_width
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.design.ports import Port
from elasticai.creator_plugins.identity.utils import load_and_plugin


class BufferedIdentity(Design):
    def __init__(self, name: str, num_input_features: int, num_input_bits: int) -> None:
        self._num_input_features = num_input_features
        self._num_input_bits = num_input_bits
        self._address_width = calculate_address_width(num_input_features)
        super().__init__(name)

    @property
    def in_feature_num(self) -> int:
        return self._num_input_features

    @property
    def out_feature_num(self) -> int:
        return self._num_input_features

    @property
    def port(self) -> Port:
        return create_port(
            x_width=self._num_input_bits,
            y_width=self._num_input_bits,
            x_count=self._num_input_features,
            y_count=self._num_input_features,
        )

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        def _save_to_vhdl(destination: SavablePath) -> None:
            template = InProjectTemplate(
                package="elasticai.creator_plugins.identity",
                file_name="vhdl/buffered_identity.tpl.vhd",
                parameters=dict(
                    name=self.name,
                    x_address_width=str(self._address_width),
                    y_address_width=str(self._address_width),
                    x_width=str(self._num_input_bits),
                    y_width=str(self._num_input_bits),
                ),
            )
            destination.create_subpath(self.name).as_file(".vhd").write(template)

        def _save_to_verilog(destination: Path) -> None:
            load_and_plugin(
                type="identity",
                id=self.name,
                params={
                    "BITWIDTH_IN": self._num_input_bits,
                    "BITWIDTH_OUT": self._num_input_bits,
                    "NUM_INPUTS": self._num_input_features,
                },
                packages=["identity"],
                path2save=destination,
            )

        if take_vhdl:
            if isinstance(destination, Path):
                destination = OnDiskPath(
                    destination.name, parent=destination.parent.as_posix()
                )
            _save_to_vhdl(destination)
        else:
            if not isinstance(destination, Path):
                raise TypeError("The Verilog export needs a pathlib.Path")
            _save_to_verilog(destination)


class BufferlessDesign(Design):
    def __init__(
        self, name: str, num_input_bits: int, num_input_features: int | None = None
    ) -> None:
        super().__init__(name)
        self._num_input_bits = num_input_bits
        self._num_input_features = num_input_features

    @property
    def in_feature_num(self) -> int:
        if self._num_input_features is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        return self._num_input_features

    @property
    def out_feature_num(self) -> int:
        return self.in_feature_num

    @property
    def port(self) -> Port:
        return create_port(x_width=self._num_input_bits, y_width=self._num_input_bits)

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        def _save_to_vhdl(destination: SavablePath) -> None:
            template = InProjectTemplate(
                package="elasticai.creator_plugins.identity",
                file_name="vhdl/bufferless_identity.tpl.vhd",
                parameters=dict(
                    name=self.name,
                    x_width=str(self._num_input_bits),
                    y_width=str(self._num_input_bits),
                ),
            )
            destination.create_subpath(self.name).as_file(".vhd").write(template)

        def _save_to_verilog(destination: Path) -> None:
            load_and_plugin(
                type="identity",
                id=self.name,
                params={
                    "BITWIDTH_IN": self._num_input_bits,
                    "BITWIDTH_OUT": self._num_input_bits,
                    "NUM_INPUTS": self.in_feature_num,
                },
                packages=["identity"],
                path2save=destination,
            )

        if take_vhdl:
            if isinstance(destination, Path):
                destination = OnDiskPath(
                    destination.name, parent=destination.parent.as_posix()
                )
            _save_to_vhdl(destination)
        else:
            if not isinstance(destination, Path):
                raise TypeError("The Verilog export needs a pathlib.Path")
            _save_to_verilog(destination)
