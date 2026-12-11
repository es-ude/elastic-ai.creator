import torch
from torch import Tensor


class MaxPool2d(torch.nn.MaxPool2d):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        ceil_mode: bool = False,
    ) -> None:
        """Max pooling over the height and width

        The maximum only selects one of the inputs, so there is no
        quantization. The output has the format of the inputs. The number of
        channels and the size are taken from the last forward pass.
        """
        super().__init__(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            return_indices=False,
            ceil_mode=ceil_mode,
        )
        self.in_features: tuple[int, int] | None = None
        self.num_channels: int | None = None

    def forward(self, x: Tensor) -> Tensor:
        """:param x: Inputs of the shape (batch, num_channels, height, width)"""
        if x.dim() != 4:
            raise ValueError(
                "Expected inputs of the shape (batch, num_channels, height, width), "
                f"got {tuple(x.shape)}"
            )
        self.num_channels = x.shape[1]
        self.in_features = (x.shape[2], x.shape[3])
        return super().forward(x)
