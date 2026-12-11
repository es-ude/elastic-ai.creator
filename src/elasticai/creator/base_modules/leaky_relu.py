from typing import Protocol

import torch
from torch import Tensor, nn

from elasticai.creator.base_modules.math_operations import QuantizeTruncate


class MathOperations(QuantizeTruncate, Protocol): ...


class LeakyReLU(torch.nn.LeakyReLU):
    def __init__(
        self,
        mathops: MathOperations,
        negative_slope: float = 1e-2,
        inplace: bool = False,
    ) -> None:
        """Leaky ReLU with a quantized output

        :param inplace: Overwrite the inputs with the quantized outputs
        """
        slope = mathops.config.round_to_rational(negative_slope)  # type: ignore
        super().__init__(negative_slope=float(slope), inplace=inplace)
        self._mathops = mathops

    def forward(self, input: Tensor) -> Tensor:
        output = self._mathops.quantize_truncate(
            nn.functional.leaky_relu(input, self.negative_slope)
        )
        if self.inplace:
            return input.copy_(output)
        return output
