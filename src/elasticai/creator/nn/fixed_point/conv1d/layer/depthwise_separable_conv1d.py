from typing import Any

from torch import Tensor

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.conv1d import Conv1d as Conv1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.conv1d.design import (
    DepthwiseSeparableConv1dDesign,
)
from elasticai.creator.nn.fixed_point.math_operations import MathOperations


class DepthwiseSeparableConv1d(DesignCreatorModule):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        """Depthwise convolution (one kernel for each channel) followed by a pointwise convolution

        There is no activation between the two convolutions. The output of the first one is
        quantized, as the output of a layer. The Verilog hardware is DWSEP_CONV1D_ARRAY /
        DWSEP_CONV1D_BRAM, which computes both with one MAC core. The hardware supports a stride, but
        no padding. The length of the input signal is taken from the first forward pass.
        """
        super().__init__()
        self._config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits)
        )
        self._mathops = MathOperations(config=self._config)
        self._signal_length: int | None = None
        self.depthwise = Conv1dBase(
            mathops=self._mathops,
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_channels,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.pointwise = Conv1dBase(
            mathops=self._mathops,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: Tensor) -> Tensor:
        self._signal_length = x.shape[-1]
        return self.pointwise(self.depthwise(x))

    def _quantized_integers(self, values: Tensor) -> list:
        return _to_integers(self._mathops.quantize(values).tolist(), self._config)

    def create_design(self, name: str) -> DepthwiseSeparableConv1dDesign:
        if self._signal_length is None:
            raise RuntimeError(
                "The length of the input signal is unknown, run one forward pass first"
            )
        return _create_design(
            name,
            self._config,
            self._signal_length,
            self.depthwise,
            self.pointwise,
            self._quantized_integers(self.depthwise.weight[:, 0, :]),
            self._bias_integers(self.depthwise),
            self._quantized_integers(self.pointwise.weight[:, :, 0]),
            self._bias_integers(self.pointwise),
        )

    def _bias_integers(self, conv: Conv1dBase) -> list[int]:
        if conv.bias is None:
            return [0] * conv.out_channels
        return self._quantized_integers(conv.bias)


def _to_integers(value: Any, config: FxpArithmetic) -> Any:
    if isinstance(value, list):
        return [_to_integers(v, config) for v in value]
    return config.cut_as_integer(value)


def _create_design(
    name: str,
    config: FxpArithmetic,
    signal_length: int,
    depthwise: Conv1dBase,
    pointwise: Conv1dBase,
    depthwise_weights: list[list[int]],
    depthwise_bias: list[int],
    pointwise_weights: list[list[int]],
    pointwise_bias: list[int],
) -> DepthwiseSeparableConv1dDesign:
    kernel_size = depthwise.kernel_size
    stride = depthwise.stride
    if depthwise.padding not in ((0,), "valid"):
        raise NotImplementedError(
            f"The hardware does not support padding, got {depthwise.padding}"
        )
    return DepthwiseSeparableConv1dDesign(
        name=name,
        total_bits=config.total_bits,
        frac_bits=config.frac_bits,
        in_channels=depthwise.in_channels,
        out_channels=pointwise.out_channels,
        signal_length=signal_length,
        kernel_size=kernel_size[0] if isinstance(kernel_size, tuple) else kernel_size,
        depthwise_weights=depthwise_weights,
        depthwise_bias=depthwise_bias,
        pointwise_weights=pointwise_weights,
        pointwise_bias=pointwise_bias,
        stride=stride[0] if isinstance(stride, tuple) else stride,
    )
