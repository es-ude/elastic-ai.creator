import torch
from torch import Tensor


class MaxPool1d(torch.nn.MaxPool1d):
    def __init__(
        self,
        in_features: int,
        kernel_size: int | tuple[int],
        num_channels: int = 1,
        stride: int | tuple[int] | None = None,
        padding: int | tuple[int] = 0,
        dilation: int | tuple[int] = 1,
        ceil_mode: bool = False,
    ) -> None:
        """Max pooling over the sequence

        The maximum only selects one of the inputs, so there is no
        quantization. The output has the format of the inputs.
        """
        super().__init__(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            return_indices=False,
            ceil_mode=ceil_mode,
        )
        self.in_features = in_features
        self.num_channels = num_channels

    def forward(self, x: Tensor) -> Tensor:
        """:param x: Inputs of the shape (batch, num_channels, in_features)"""
        shape = (self.num_channels, self.in_features)
        if x.dim() != 3 or tuple(x.shape[1:]) != shape:
            raise ValueError(
                f"Expected inputs of the shape (batch, {shape[0]}, {shape[1]}), "
                f"got {tuple(x.shape)}"
            )
        return super().forward(x)
