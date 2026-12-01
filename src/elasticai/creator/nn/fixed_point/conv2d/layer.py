from typing import Any

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.conv2d import Conv2d as Conv2dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.math_operations import MathOperations
from elasticai.creator.vhdl.design.design import Design


class Conv2d(DesignCreatorModule, Conv2dBase):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        bias: bool = True,
        device: Any = None,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] | str = 0,
    ) -> None:
        """2d convolution with fixed-point weights, bias and outputs

        Only available in software, there is no hardware export.

        :param total_bits:      Total number of bits
        :param frac_bits:       Number of fraction bits
        :param in_channels:     Number of input channels
        :param out_channels:    Number of output channels
        :param kernel_size:     Size of the kernel, (height, width) or one value
        :param bias:            Whether a bias is added
        :param device:          Device of the parameters
        :param stride:          Stride, (height, width) or one value
        :param padding:         Zero padding of the inputs
        """
        config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
        )
        super().__init__(
            operations=MathOperations(config=config),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
            device=device,
        )

    def create_design(self, name: str) -> Design:
        raise NotImplementedError("Conv2d is only available in software")
