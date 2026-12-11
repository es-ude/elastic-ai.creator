import torch
from torch import Tensor


class MaxPool1d(torch.nn.MaxPool1d):
    def __init__(
        self,
        kernel_size: int | tuple[int],
        stride: int | tuple[int] | None = None,
        padding: int | tuple[int] = 0,
        dilation: int | tuple[int] = 1,
        ceil_mode: bool = False,
    ) -> None:
        """Max pooling over the sequence

        The maximum only selects one of the inputs, so there is no
        quantization. The output has the format of the inputs. The number of
        channels and the length of the sequence are taken from the last forward pass.
        """
        super().__init__(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            return_indices=False,
            ceil_mode=ceil_mode,
        )
        self.in_features: int | None = None
        self.num_channels: int | None = None

    def forward(self, x: Tensor) -> Tensor:
        """:param x: Inputs of the shape (batch, num_channels, in_features)"""
        if x.dim() != 3:
            raise ValueError(
                "Expected inputs of the shape (batch, num_channels, in_features), "
                f"got {tuple(x.shape)}"
            )
        self.num_channels, self.in_features = x.shape[1], x.shape[2]
        return super().forward(x)
