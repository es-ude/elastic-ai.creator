from typing import Protocol

import torch
from torch import Tensor

from elasticai.creator.base_modules.math_operations import QuantizeTruncate


class MathOperations(QuantizeTruncate, Protocol): ...


class HardSigmoid(torch.nn.Hardsigmoid):
    def __init__(self, mathops: MathOperations, inplace: bool = False) -> None:
        """Hard sigmoid with a fixed slope of 1/4: clamp(x / 4 + 0.5, 0, 1)

        The slope is a shift by two bits in hardware. PyTorch uses 1/6.

        :param inplace: Overwrite the inputs with the quantized outputs
        """
        super().__init__(inplace=inplace)
        self._mathops = mathops
        self._slope = 1 / 4

    def forward(self, input: Tensor) -> Tensor:
        output = self._mathops.quantize_truncate(
            torch.clamp(input=self._slope * input + 0.5, min=0.0, max=1.0)
        )
        if self.inplace:
            return input.copy_(output)
        return output
