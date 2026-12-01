from typing import cast

import torch

from elasticai.creator.arithmetic import FxpArithmetic
from elasticai.creator.base_modules.conv1d import MathOperations as Conv1dOps
from elasticai.creator.base_modules.conv2d import MathOperations as Conv2dOps
from elasticai.creator.base_modules.linear import MathOperations as LinearOps
from elasticai.creator.base_modules.lstm_cell import MathOperations as LSTMOps
from elasticai.creator.nn.fixed_point.fxp_round_cut import (
    CutToFixedPoint,
    FloorToFixedPoint,
    HardwareRoundToFixedPoint,
    RoundToFixedPoint,
    StochasticRoundToFixedPoint,
)


class MathOperations(LinearOps, Conv1dOps, Conv2dOps, LSTMOps):
    def __init__(self, config: FxpArithmetic) -> None:
        self.config = config

    def _cut(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, CutToFixedPoint.apply(a, self.config))

    def _floor(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, FloorToFixedPoint.apply(a, self.config))

    def _round(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, RoundToFixedPoint.apply(a, self.config))

    def _stochastic_round(self, a: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        return cast(
            torch.Tensor,
            StochasticRoundToFixedPoint.apply(a, self.config, strength),
        )

    def round(self, a: torch.Tensor) -> torch.Tensor:
        return self._round(a)

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.add(a, b)

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)

    def mul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mul(a, b)

    def quantize(self, a: torch.Tensor, strength: float = 0.0) -> torch.Tensor:
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength has to be between 0 and 1, got {strength}")
        if strength == 0.0:
            return self.quantize_hardware(a)
        return self._stochastic_round(a, strength)

    def quantize_hardware(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, HardwareRoundToFixedPoint.apply(a, self.config))

    def quantize_truncate(self, a: torch.Tensor) -> torch.Tensor:
        return self._floor(a)

    def twos_scaling(self, a: torch.Tensor) -> torch.Tensor:
        return torch.pow(2, a)

    def get_exponent(self, a: torch.Tensor) -> torch.Tensor:
        return torch.round(torch.log2(torch.abs(a)))
