from torch import Tensor

from elasticai.creator.base_modules.maxpool1d import MaxPool1d as MaxPool1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import MaxPooling1d as MaxPooling1dDesign


class MaxPooling1d(DesignCreatorModule, MaxPool1dBase):
    def __init__(
        self,
        total_bits: int,
        kernel_size: int,
        stride: int | None = None,
        padding: int = 0,
        dilation: int = 1,
        ceil_mode: bool = False,
    ) -> None:
        """Max pooling over the sequence

        The maximum of fixed-point values is a fixed-point value of the same
        format, so no quantization is needed and no number of fraction bits.
        The hardware supports any stride, but no padding,
        no dilation and no ceil_mode.

        :param total_bits:      Total number of bits
        :param kernel_size:     Size of the pooling windows. The sequence length
                                and the number of channels are taken from the
                                first forward pass.
        :param stride:          Step between two windows, default: kernel_size.
                                Samples which do not fill a window are ignored.
        :param padding:         Implicit negative infinity padding on both sides
        :param dilation:        Spacing between the values of a window
        :param ceil_mode:       Use ceil instead of floor for the output length
        """
        if kernel_size < 1:
            raise ValueError("kernel_size has to be at least 1")
        super().__init__(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            ceil_mode=ceil_mode,
        )
        self._total_bits = total_bits
        self._window = kernel_size
        self._padding = padding
        self._dilation = dilation

    def forward(self, x: Tensor) -> Tensor:
        extent = self._dilation * (self._window - 1) + 1
        if x.dim() == 3 and extent > x.shape[2] + 2 * self._padding:
            raise ValueError("kernel_size has to be between 1 and in_features")
        return super().forward(x)

    def create_design(self, name: str) -> MaxPooling1dDesign:
        if self.in_features is None or self.num_channels is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        if self._padding != 0 or self._dilation != 1 or self.ceil_mode:
            raise NotImplementedError(
                "The hardware needs no padding, no dilation and no ceil_mode"
            )
        return MaxPooling1dDesign(
            name=name,
            total_bits=self._total_bits,
            in_features=self.in_features,
            num_channels=self.num_channels,
            kernel_size=int(self.kernel_size),  # type: ignore
            stride=int(self.stride),  # type: ignore
        )
