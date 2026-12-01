from typing import Protocol

import torch
from torch import Tensor

from elasticai.creator.base_modules.math_operations import QuantizeTruncate


class MathOperations(QuantizeTruncate, Protocol): ...


class AvgPool1d(torch.nn.Module):
    def __init__(
        self, operations: MathOperations, in_features: int, num_channels: int = 1
    ) -> None:
        """Global average pooling over the sequence

        The average is passed to quantize_truncate of the operations. It is
        computed in float64, which keeps a floor exact for long sequences and
        wide formats.
        """
        super().__init__()
        self._operations = operations
        self.in_features = in_features
        self.num_channels = num_channels

    def forward(self, x: Tensor) -> Tensor:
        """
        :param x: Inputs of the shape (batch, num_channels, in_features)
        :return:  Averages of the shape (batch, num_channels, 1)
        """
        shape = (self.num_channels, self.in_features)
        if x.dim() != 3 or tuple(x.shape[1:]) != shape:
            raise ValueError(
                f"Expected inputs of the shape (batch, {shape[0]}, {shape[1]}), "
                f"got {tuple(x.shape)}"
            )
        average = x.double().sum(dim=-1, keepdim=True) / self.in_features
        return self._operations.quantize_truncate(average).to(x.dtype)
