import os
from pathlib import Path as FsPath
from typing import cast

from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.file_generation.savable import Path
from elasticai.creator.file_generation.template import (
    InProjectTemplate,
    module_to_package,
)
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.design.ports import Port
from elasticai.creator.vhdl.fxp_deprecation import warn_fxp_vhdl_deprecated
from elasticai.creator.vhdl.shared_designs.rom import (
    Rom,
)

from .testbench import Conv1dDesignProtocol


def generate_parameters_from_port(port: Port) -> dict[str, str]:
    params = {}
    for signal in port:
        if signal.width > 0:
            params[f"{signal.name}_width"] = str(signal.width)
    return params


class Conv1dDesign(Design, Conv1dDesignProtocol):
    def __init__(
        self,
        name: str,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        signal_length: int,
        kernel_size: int,
        weights: list[list[list[int]]],
        bias: list[int],
        stride: int = 1,
    ) -> None:
        super().__init__(name=name)
        self._total_bits = total_bits
        self._frac_bits = frac_bits
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._input_signal_length = signal_length
        self._kernel_size = kernel_size
        self._weights = weights
        self._bias = bias
        self._stride = stride
        self.output_signal_length = (
            self.input_signal_length - self.kernel_size
        ) // self.stride + 1
        self._port = create_port(
            x_width=self._total_bits,
            y_width=self._total_bits,
            x_count=self.input_signal_length * self._in_channels,
            y_count=self.output_signal_length * self._out_channels,
        )

    @property
    def input_signal_length(self) -> int:
        return self._input_signal_length

    @property
    def kernel_size(self) -> int:
        return self._kernel_size

    @property
    def stride(self) -> int:
        return self._stride

    @property
    def in_feature_num(self) -> int:
        return self.in_channels * self.input_signal_length

    @property
    def out_feature_num(self) -> int:
        return self.out_channels * self.output_signal_length

    @property
    def port(self) -> Port:
        return self._port

    @property
    def in_channels(self) -> int:
        return self._in_channels

    @property
    def out_channels(self) -> int:
        return self._out_channels

    @staticmethod
    def _flatten_params(params: list[list[list[int]]]) -> list[int]:
        result = []
        for list_of_lists in params:
            for list_of_int in list_of_lists:
                result.extend(list_of_int)
        return result

    def save_to(
        self,
        destination: Path | FsPath,
        take_vhdl: bool = True,
        num_mult: int = 1,
        shared_destination: FsPath | None = None,
        use_lut_mult: bool = False,
        use_bram: bool = False,
    ) -> None:
        """Writes the hardware description of the layer.
        :param destination: Folder (Verilog) or path of the file generation (VHDL)
        :param take_vhdl: VHDL export instead of Verilog
        :param num_mult: Verilog only, number of parallel multipliers
        :param shared_destination: Verilog only, folder for the modules which several
            layers use (default: destination)
        :param use_lut_mult: Verilog only, multipliers in logic cells instead of DSP slices
        :param use_bram: Verilog only, weights and bias are kept in a BRAM instead of constants
        """
        if take_vhdl and use_bram:
            raise ValueError("use_bram needs the Verilog export (take_vhdl=False)")
        if take_vhdl:
            if isinstance(destination, FsPath):
                destination = OnDiskPath(
                    destination.name, parent=destination.parent.as_posix()
                )
            self._save_to_vhdl(cast(Path, destination))
        else:
            self._save_to_verilog(
                destination, num_mult, shared_destination, use_lut_mult, use_bram
            )

    def _save_to_verilog(
        self,
        destination: Path | FsPath,
        num_mult: int,
        shared_destination: FsPath | None,
        use_lut_mult: bool = False,
        use_bram: bool = False,
    ) -> None:
        from elasticai.creator.arithmetic import FxpConverter, FxpParams
        from elasticai.creator_plugins.bram.utils import write_mem_file
        from elasticai.creator_plugins.conv1d.utils import (
            build_parameter_memory,
            load_and_plugin,
        )
        from elasticai.creator_plugins.mac.utils import estimate_bits_oversize

        if not isinstance(destination, (str, os.PathLike)):
            raise TypeError(
                "The Verilog export needs a directory as pathlib.Path or str, "
                f"got {type(destination).__name__}"
            )
        converter = FxpConverter(
            FxpParams(
                total_bits=self._total_bits, frac_bits=self._frac_bits, signed=True
            )
        )
        params: dict[str, int | str] = {
            "BITWIDTH": self._total_bits,
            "LENGTH": self.input_signal_length,
            "CH_IN": self.in_channels,
            "CH_OUT": self.out_channels,
            "KERNEL_SIZE": self.kernel_size,
            "STRIDE": self.stride,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": self._frac_bits,
            "BITS_SCALE_DOUT": self._frac_bits,
            "BITS_OVERSIZE": estimate_bits_oversize(
                weights=[
                    [value for kernel in kernels for value in kernel]
                    for kernels in self._weights
                ],
                bias=self._bias,
                bitwidth=self._total_bits,
                bits_scale_bias=self._frac_bits,
                bits_scale_dout=self._frac_bits,
            ),
        }
        mem_file = f"{self.name}_params.mem"
        if use_bram:
            params["BRAM_PATH"] = mem_file
        else:
            params["WEIGHTS"] = converter.integer_to_decimal_string_array_verilog(
                self._flatten_params(self._weights)
            )
            params["BIAS"] = converter.integer_to_decimal_string_array_verilog(
                self._bias
            )
        load_and_plugin(
            type="conv1d_bram" if use_bram else "conv1d_array",
            id=self.name,
            params=params,
            packages=["conv1d"],
            path2save=os.fspath(destination),
            path2shared=shared_destination,
            use_lut_mult=use_lut_mult,
        )
        if use_bram:
            write_mem_file(
                FsPath(os.fspath(destination)) / mem_file,
                data=build_parameter_memory(
                    weights=self._weights,
                    bias=self._bias,
                    bitwidth=self._total_bits,
                    num_mult=num_mult,
                ),
                bitwidth=self._total_bits * num_mult,
            )

    def _save_to_vhdl(self, destination: Path) -> None:
        if self.stride != 1:
            raise NotImplementedError(
                f"The VHDL export only supports a stride of 1, got {self.stride}"
            )
        warn_fxp_vhdl_deprecated(self.name)
        print(self.name)
        rom_name = dict(weights=f"{self.name}_w_rom", bias=f"{self.name}_b_rom")
        template = InProjectTemplate(
            package=module_to_package(self.__module__),
            file_name="conv1d.tpl.vhd",
            parameters=dict(
                frac_width=str(self._frac_bits),
                in_channels=str(self._in_channels),
                out_channels=str(self._out_channels),
                kernel_size=str(self.kernel_size),
                vector_width=str(self.input_signal_length),
                name=self.name,
            )
            | generate_parameters_from_port(self._port),
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)

        core_component = InProjectTemplate(
            package=module_to_package(self.__module__),
            file_name="conv1d_function.tpl.vhd",
            parameters={
                "rom_name_weights": rom_name["weights"],
                "rom_name_bias": rom_name["bias"],
            },
        )
        destination.create_subpath(f"{self.name}_fxp_MAC_RoundToZero").as_file(
            ".vhd"
        ).write(core_component)

        mac = InProjectTemplate(
            package="elasticai.creator.nn.fixed_point.mac",
            file_name="fxp_mac.tpl.vhd",
            parameters={},
        )
        destination.create_subpath("fxp_mac").as_file(".vhd").write(mac)

        weights_rom = Rom(
            name=rom_name["weights"],
            data_width=self._total_bits,
            values_as_integers=self._flatten_params(self._weights),
        )
        weights_rom.save_to(destination)

        bias_rom = Rom(
            name=rom_name["bias"],
            data_width=self._total_bits,
            values_as_integers=self._bias,
        )
        bias_rom.save_to(destination)
