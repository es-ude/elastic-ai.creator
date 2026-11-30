import torch

from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import MaxPooling1d as MaxPooling1dDesign


class MaxPooling1d(DesignCreatorModule, torch.nn.MaxPool1d):
    def __init__(
        self,
        total_bits: int,
        in_features: int,
        kernel_size: int,
        num_channels: int = 1,
    ) -> None:
        """Max pooling over the sequence with non-overlapping windows

        The maximum of fixed-point values is a fixed-point value of the same
        format, so no quantization is needed and no number of fraction bits.

        :param total_bits:      Total number of bits
        :param in_features:     Sequence length of the inputs
        :param kernel_size:     Size and stride of the pooling windows. Samples
                                which do not fill a window are ignored.
        :param num_channels:    Number of channels
        """
        if not 1 <= kernel_size <= in_features:
            raise ValueError("kernel_size has to be between 1 and in_features")
        super().__init__(kernel_size=kernel_size, stride=kernel_size)
        self._total_bits = total_bits
        self._in_features = in_features
        self._num_channels = num_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """:param x: Inputs of the shape (batch, num_channels, in_features)"""
        _check_shape(x, self._num_channels, self._in_features)
        return super().forward(x)

    def create_design(self, name: str) -> MaxPooling1dDesign:
        return MaxPooling1dDesign(
            name=name,
            total_bits=self._total_bits,
            in_features=self._in_features,
            num_channels=self._num_channels,
            kernel_size=int(self.kernel_size),  # type: ignore
        )


def _check_shape(x: torch.Tensor, num_channels: int, in_features: int) -> None:
    if x.dim() != 3 or tuple(x.shape[1:]) != (num_channels, in_features):
        raise ValueError(
            f"Expected inputs of the shape (batch, {num_channels}, {in_features}), "
            f"got {tuple(x.shape)}"
        )
