from typing import Protocol

import torch
from torch import Tensor

from elasticai.creator.base_modules.math_operations import QuantizeTruncate


class MathOperations(QuantizeTruncate, Protocol): ...


class AvgPool1d(torch.nn.Module):
    def __init__(
        self,
        mathops: MathOperations,
        kernel_size: int | None = None,
        stride: int | None = None,
    ) -> None:
        """Average pooling over the sequence without padding

        The average is passed to quantize_truncate of the math operations. It is
        computed in float64, which keeps a floor exact for long sequences and
        wide formats (float32 on an MPS device, which has no float64). Values
        which do not fill a window are ignored. There is no
        padding. The number of channels and the length of the sequence are taken
        from the last forward pass.

        :param mathops:  Quantization of the averages
        :param kernel_size: Size of the windows, default: the whole sequence
                            (global average)
        :param stride:      Step between two windows, default: kernel_size
                            (non-overlapping windows)
        """
        super().__init__()
        self._mathops = mathops
        self.kernel_size = kernel_size
        self.stride = stride
        self.window: int | None = None
        self.step: int | None = None
        self.in_features: int | None = None
        self.num_channels: int | None = None

    def forward(self, x: Tensor) -> Tensor:
        """
        :param x: Inputs of the shape (batch, num_channels, in_features)
        :return:  Averages of the shape
                  (batch, num_channels, (in_features - window) // step + 1)
        """
        if x.dim() != 3:
            raise ValueError(
                "Expected inputs of the shape (batch, num_channels, in_features), "
                f"got {tuple(x.shape)}"
            )
        self.num_channels, self.in_features = x.shape[1], x.shape[2]
        window = self.in_features if self.kernel_size is None else self.kernel_size
        if not 1 <= window <= self.in_features:
            raise ValueError("kernel_size has to be between 1 and in_features")
        step = window if self.stride is None else self.stride
        if step < 1:
            raise ValueError("stride has to be at least 1")
        self.window = window
        self.step = step
        windows = x.unfold(-1, window, step)
        dtype = torch.float32 if x.device.type == "mps" else torch.float64
        average = windows.to(dtype).sum(dim=-1) / window
        return self._mathops.quantize_truncate(average).to(x.dtype)
