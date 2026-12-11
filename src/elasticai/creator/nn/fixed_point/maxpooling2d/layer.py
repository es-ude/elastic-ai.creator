from torch import Tensor
from torch.nn.modules.utils import _pair

from elasticai.creator.base_modules.maxpool2d import MaxPool2d as MaxPool2dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.vhdl.design.design import Design


class MaxPooling2d(DesignCreatorModule, MaxPool2dBase):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        ceil_mode: bool = False,
    ) -> None:
        """Max pooling over height and width

        The maximum of fixed-point values is a fixed-point value of the same
        format, so no quantization is needed. Only available in software, there
        is no hardware export.

        :param kernel_size:     Size of the pooling windows
        :param stride:          Step between two windows, default: kernel_size.
                                Samples which do not fill a window are ignored.
        :param padding:         Implicit negative infinity padding on both sides
        :param dilation:        Spacing between the values of a window
        :param ceil_mode:       Use ceil instead of floor for the output size
        """
        window = _pair(kernel_size)
        if any(k < 1 for k in window):
            raise ValueError("kernel_size has to be at least 1")
        super().__init__(
            kernel_size=window,
            stride=stride,
            padding=padding,
            dilation=dilation,
            ceil_mode=ceil_mode,
        )
        self._window = window

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 4:
            dilation, padding = _pair(self.dilation), _pair(self.padding)
            if any(
                d * (k - 1) + 1 > size + 2 * p
                for k, d, p, size in zip(self._window, dilation, padding, x.shape[2:])
            ):
                raise ValueError("kernel_size has to be between 1 and in_features")
        return super().forward(x)

    def create_design(self, name: str) -> Design:
        raise NotImplementedError("MaxPooling2d is only available in software")
