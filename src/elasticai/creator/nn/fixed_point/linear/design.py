from itertools import chain
from pathlib import Path

from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.file_generation.template import (
    InProjectTemplate,
    module_to_package,
)
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.design.ports import Port
from elasticai.creator.vhdl.fxp_deprecation import warn_fxp_vhdl_deprecated
from elasticai.creator.vhdl.shared_designs.rom import Rom


class LinearDesign(Design):
    def __init__(
        self,
        *,
        in_feature_num: int,
        out_feature_num: int,
        total_bits: int,
        frac_bits: int,
        weights: list[list[int]],
        bias: list[int],
        name: str,
        work_library_name: str = "work",
        resource_option: str = "auto",
    ) -> None:
        super().__init__(name=name)
        self._name = name
        self.weights = weights
        self.bias = bias
        self._in_feature_num = in_feature_num
        self._out_feature_num = out_feature_num
        self.work_library_name = work_library_name
        self.resource_option = resource_option
        self._frac_width = frac_bits
        self._data_width = total_bits
        self.x_addr_width = self.port["x_address"].width
        self.y_addr_width = self.port["y_address"].width

    @property
    def name(self):
        return self._name

    @property
    def in_feature_num(self) -> int:
        return self._in_feature_num

    @property
    def out_feature_num(self) -> int:
        return self._out_feature_num

    @property
    def frac_width(self) -> int:
        return self._frac_width

    @property
    def data_width(self) -> int:
        return self._data_width

    @property
    def port(self) -> Port:
        return create_port(
            x_width=self.data_width,
            y_width=self.data_width,
            x_count=self.in_feature_num,
            y_count=self.out_feature_num,
        )

    def _template_parameters(self) -> dict[str, str]:
        return dict(
            (key, str(getattr(self, key)))
            for key in (
                "data_width",
                "frac_width",
                "x_addr_width",
                "y_addr_width",
                "in_feature_num",
                "out_feature_num",
            )
        )

    def save_to(
        self,
        destination: SavablePath | Path,
        take_vhdl: bool = True,
        num_mult: int = 1,
        use_bram: bool = False,
        shared_destination: Path | None = None,
        use_lut_mult: bool = False,
    ) -> None:
        """Writes the hardware description of the layer.
        :param destination: Folder (Verilog: pathlib.Path) or path of the file generation (VHDL)
        :param take_vhdl: VHDL export instead of Verilog
        :param num_mult: Verilog only, number of parallel multipliers
        :param use_bram: Verilog only, the parameters are kept in a BRAM instead of ROMs
            of logic cells
        :param shared_destination: Verilog only, folder for the modules which several
            layers use (default: destination)
        :param use_lut_mult: Verilog only, multipliers in logic cells instead of DSP slices
        """
        if take_vhdl and use_bram:
            raise ValueError("use_bram needs the Verilog export (take_vhdl=False)")

        def _save_to_vhdl(destination: SavablePath) -> None:
            rom_name = f"{self.name}_rom"
            rom_params = list(
                chain.from_iterable([a + [b] for a, b in zip(self.weights, self.bias)])
            )

            template = InProjectTemplate(
                package=module_to_package(self.__module__),
                file_name="linear.tpl.vhd",
                parameters=dict(
                    layer_name=self.name,
                    params_rom_name=rom_name,
                    work_library_name=self.work_library_name,
                    resource_option=f'"{self.resource_option}"',
                    log2_max_value="31",
                    **self._template_parameters(),
                ),
            )
            destination.create_subpath(self.name).as_file(".vhd").write(template)

            Rom(
                name=rom_name,
                data_width=self.data_width,
                values_as_integers=rom_params,
            ).save_to(destination)

        def _save_to_verilog(destination: Path, num_mult: int) -> None:
            from elasticai.creator.arithmetic import FxpConverter, FxpParams
            from elasticai.creator_plugins.bram.utils import write_mem_file
            from elasticai.creator_plugins.linear.utils import (
                build_parameter_memory,
                load_and_plugin,
            )
            from elasticai.creator_plugins.mac.utils import estimate_bits_oversize

            params: dict[str, int | str] = {
                "BITWIDTH": self._data_width,
                "NUM_MULT": num_mult,
                "SIZE_INPUT": self._in_feature_num,
                "SIZE_OUTPUT": self._out_feature_num,
                "BITS_SCALE_BIAS": self._frac_width,
                "BITS_SCALE_DOUT": self._frac_width,
            }
            mem_file = f"{self.name}_params.mem"

            if use_bram:
                params["BRAM_PATH"] = mem_file
            else:
                conv = FxpConverter(
                    FxpParams(
                        total_bits=self._data_width,
                        frac_bits=self._frac_width,
                        signed=True,
                    )
                )
                weights = list(chain.from_iterable([a for a in self.weights]))
                params |= {
                    "BITS_OVERSIZE": estimate_bits_oversize(
                        weights=self.weights,
                        bias=self.bias,
                        bitwidth=self._data_width,
                        bits_scale_bias=self._frac_width,
                        bits_scale_dout=self._frac_width,
                    ),
                    "WEIGHTS": conv.integer_to_decimal_string_array_verilog(weights),
                    "BIAS": conv.integer_to_decimal_string_array_verilog(self.bias),
                }

            load_and_plugin(
                type="linear_bram" if use_bram else "linear_array",
                id=self.name,
                params=params,
                packages=["linear"],
                path2save=destination,
                path2shared=shared_destination,
                use_lut_mult=use_lut_mult,
            )
            if use_bram:
                write_mem_file(
                    destination / mem_file,
                    data=build_parameter_memory(
                        weights=self.weights,
                        bias=self.bias,
                        bitwidth=self._data_width,
                        num_mult=num_mult,
                    ),
                    bitwidth=self._data_width * num_mult,
                )

        if take_vhdl:
            warn_fxp_vhdl_deprecated(self.name)
            if isinstance(destination, Path):
                destination = OnDiskPath(
                    destination.name, parent=destination.parent.as_posix()
                )
            _save_to_vhdl(destination=destination)
        else:
            if not isinstance(destination, Path):
                raise TypeError("The Verilog export needs a pathlib.Path")
            _save_to_verilog(destination=destination, num_mult=num_mult)
