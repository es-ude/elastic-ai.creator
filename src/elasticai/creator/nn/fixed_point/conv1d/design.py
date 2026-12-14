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
        groups: int = 1,
    ) -> None:
        super().__init__(name=name)
        if groups < 1 or in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError(
                f"in_channels ({in_channels}) and out_channels ({out_channels}) "
                f"have to be divisible by groups ({groups})"
            )
        self._groups = groups
        self._total_bits = total_bits
        self._frac_bits = frac_bits
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._input_signal_length = signal_length
        self._kernel_size = kernel_size
        self._weights = weights
        self._bias = bias
        self._stride = stride
        self._pool_mode = 0
        self._pool_size = 1
        self._pool_stride = 1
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
    def total_bits(self) -> int:
        return self._total_bits

    @property
    def input_signal_length(self) -> int:
        return self._input_signal_length

    @property
    def groups(self) -> int:
        """Number of groups, the output channels of a group only see the input channels of the same group"""
        return self._groups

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
        return self.out_channels * self.pooled_length

    @property
    def pool_mode(self) -> int:
        """0: no pooling, 1: maximum, 2: average"""
        return self._pool_mode

    @property
    def pool_size(self) -> int:
        """Size of the pooling window which is fused into the convolution"""
        return self._pool_size

    @property
    def pool_stride(self) -> int:
        """Step between two pooling windows"""
        return self._pool_stride

    @property
    def pooled_length(self) -> int:
        """Number of values of each channel after the pooling"""
        if self._pool_mode == 0:
            return self.output_signal_length
        return (self.output_signal_length - self._pool_size) // self._pool_stride + 1

    def fuse_pooling(self, mode: int, size: int, stride: int | None = None) -> None:
        """Lets the Verilog module of the convolution pool its results.

        The windows can overlap (stride < size) or have gaps (stride > size). The
        values at the end of the output which do not fill a window are ignored. The
        setting replaces a former one.

        :param mode: 0: no pooling, 1: maximum, 2: average (rounded down)
        :param size: Size of the pooling windows
        :param stride: Step between two windows, default: size
        """
        if mode not in (0, 1, 2):
            raise ValueError("mode has to be 0 (none), 1 (maximum) or 2 (average)")
        if mode == 0:
            size = 1
            stride = 1
        if stride is None:
            stride = size
        if stride < 1:
            raise ValueError(f"stride has to be at least 1, got {stride}")
        if not 1 <= size <= self.output_signal_length:
            raise ValueError(
                f"size has to be between 1 and {self.output_signal_length}, got {size}"
            )
        if mode == 2 and size & (size - 1) != 0:
            raise ValueError(f"The average needs a power of two, got {size}")
        self._pool_mode = mode
        self._pool_size = size
        self._pool_stride = stride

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

        With groups > 1 the Verilog modules GROUPED_CONV1D_ARRAY / GROUPED_CONV1D_BRAM are used.
        """
        if take_vhdl and use_bram:
            raise ValueError("use_bram needs the Verilog export (take_vhdl=False)")
        if take_vhdl:
            if self.groups != 1:
                raise NotImplementedError(
                    f"The VHDL export does not support groups, got {self.groups}"
                )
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
        from elasticai.creator_plugins.conv1d.utils import load_and_plugin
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
            "POOL_MODE": self.pool_mode,
            "POOL_SIZE": self.pool_size,
            "POOL_STEP": self.pool_stride,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": self._frac_bits,
            "BITS_SCALE_DOUT": self._frac_bits,
            "BITS_OVERSIZE": estimate_bits_oversize(
                weights=self._oversize_rows(),
                bias=self._oversize_bias(),
                bitwidth=self._total_bits,
                bits_scale_bias=self._frac_bits,
                bits_scale_dout=self._frac_bits,
            ),
        }
        if self.groups != 1:
            params["GROUPS"] = self.groups
        mem_file = f"{self.name}_params.mem"
        if use_bram:
            params["BRAM_PATH"] = mem_file
        else:
            params["WEIGHTS"] = converter.integer_to_decimal_string_array_verilog(
                self._array_weights(num_mult)
            )
            params["BIAS"] = converter.integer_to_decimal_string_array_verilog(
                self._array_bias()
            )
        load_and_plugin(
            type=f"{self._verilog_type}_{'bram' if use_bram else 'array'}",
            id=self.name,
            params=self._module_parameters(params),
            packages=["conv1d"],
            path2save=os.fspath(destination),
            path2shared=shared_destination,
            use_lut_mult=use_lut_mult,
        )
        if use_bram:
            write_mem_file(
                FsPath(os.fspath(destination)) / mem_file,
                data=self._memory_words(num_mult),
                bitwidth=self._total_bits * num_mult,
            )

    @property
    def _verilog_type(self) -> str:
        return "grouped_conv1d" if self.groups != 1 else "conv1d"

    def _module_parameters(self, params: dict[str, int | str]) -> dict[str, int | str]:
        return params

    def _oversize_rows(self) -> list[list[int]]:
        return [
            [value for kernel in kernels for value in kernel]
            for kernels in self._weights
        ]

    def _oversize_bias(self) -> list[int]:
        return self._bias

    def _array_weights(self, num_mult: int) -> list[int]:
        return self._flatten_params(self._weights)

    def _array_bias(self) -> list[int]:
        return self._bias

    def _memory_words(self, num_mult: int) -> list[int]:
        from elasticai.creator_plugins.conv1d.utils import build_parameter_memory

        return build_parameter_memory(
            weights=self._weights,
            bias=self._bias,
            bitwidth=self._total_bits,
            num_mult=num_mult,
        )

    def _save_to_vhdl(self, destination: Path) -> None:
        if self.pool_mode != 0:
            raise NotImplementedError("The VHDL export does not fuse a pooling")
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


class PointwiseConv1dDesign(Conv1dDesign):
    """Convolution with a kernel of size 1, which mixes the channels at each position.

    The weights are given as [out_channels][in_channels].
    """

    def __init__(
        self,
        name: str,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        signal_length: int,
        weights: list[list[int]],
        bias: list[int],
    ) -> None:
        super().__init__(
            name=name,
            total_bits=total_bits,
            frac_bits=frac_bits,
            in_channels=in_channels,
            out_channels=out_channels,
            signal_length=signal_length,
            kernel_size=1,
            weights=[[[w] for w in row] for row in weights],
            bias=bias,
        )
        self._pointwise_weights = weights

    @property
    def _verilog_type(self) -> str:
        return "pointwise_conv1d"

    def _save_to_vhdl(self, destination: Path) -> None:
        raise NotImplementedError(
            "The VHDL export does not support a pointwise convolution"
        )

    def _module_parameters(self, params: dict[str, int | str]) -> dict[str, int | str]:
        return {k: v for k, v in params.items() if k not in ("KERNEL_SIZE", "STRIDE")}

    def _array_weights(self, num_mult: int) -> list[int]:
        from elasticai.creator_plugins.conv1d.utils import (
            pointwise_weights_in_hardware_order,
        )

        return list(
            reversed(
                pointwise_weights_in_hardware_order(self._pointwise_weights, num_mult)
            )
        )

    def _memory_words(self, num_mult: int) -> list[int]:
        from elasticai.creator_plugins.conv1d.utils import (
            build_pointwise_parameter_memory,
        )

        return build_pointwise_parameter_memory(
            weights=self._pointwise_weights,
            bias=self._bias,
            bitwidth=self._total_bits,
            num_mult=num_mult,
        )


class DepthwiseSeparableConv1dDesign(Conv1dDesign):
    """Depthwise convolution followed by a pointwise convolution without an activation between them.

    The depthwise kernels are given as [in_channels][kernel_size], the pointwise
    weights as [out_channels][in_channels]. The values between the two convolutions have
    the bit width of the layer, as the output of a layer.
    """

    def __init__(
        self,
        name: str,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        signal_length: int,
        kernel_size: int,
        depthwise_weights: list[list[int]],
        depthwise_bias: list[int],
        pointwise_weights: list[list[int]],
        pointwise_bias: list[int],
        stride: int = 1,
    ) -> None:
        super().__init__(
            name=name,
            total_bits=total_bits,
            frac_bits=frac_bits,
            in_channels=in_channels,
            out_channels=out_channels,
            signal_length=signal_length,
            kernel_size=kernel_size,
            weights=[[[w] for w in row] for row in pointwise_weights],
            bias=pointwise_bias,
            stride=stride,
        )
        self._depthwise_weights = depthwise_weights
        self._depthwise_bias = depthwise_bias
        self._pointwise_weights = pointwise_weights

    @property
    def _verilog_type(self) -> str:
        return "dwsep_conv1d"

    def _save_to_vhdl(self, destination: Path) -> None:
        raise NotImplementedError(
            "The VHDL export does not support a depthwise separable convolution"
        )

    def _oversize_rows(self) -> list[list[int]]:
        return [*self._depthwise_weights, *self._pointwise_weights]

    def _oversize_bias(self) -> list[int]:
        return [*self._depthwise_bias, *self._bias]

    def _array_weights(self, num_mult: int) -> list[int]:
        from elasticai.creator_plugins.conv1d.utils import (
            separable_weights_in_hardware_order,
        )

        return list(
            reversed(
                separable_weights_in_hardware_order(
                    self._depthwise_weights, self._pointwise_weights, num_mult
                )
            )
        )

    def _array_bias(self) -> list[int]:
        return [*self._bias, *self._depthwise_bias]

    def _memory_words(self, num_mult: int) -> list[int]:
        from elasticai.creator_plugins.conv1d.utils import (
            build_separable_parameter_memory,
        )

        return build_separable_parameter_memory(
            depthwise=self._depthwise_weights,
            depthwise_bias=self._depthwise_bias,
            pointwise=self._pointwise_weights,
            pointwise_bias=self._bias,
            bitwidth=self._total_bits,
            num_mult=num_mult,
        )
