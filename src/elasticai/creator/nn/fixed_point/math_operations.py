from typing import cast

import torch

from elasticai.creator.arithmetic import FxpArithmetic
from elasticai.creator.base_modules.conv1d import MathOperations as Conv1dOps
from elasticai.creator.base_modules.linear import MathOperations as LinearOps
from elasticai.creator.base_modules.lstm_cell import MathOperations as LSTMOps
from elasticai.creator.nn.fixed_point.fxp_round_cut import (
    CutToFixedPoint,
    FloorToFixedPoint,
    RoundToFixedPoint,
    StochasticRoundToFixedPoint,
)


class MathOperations(LinearOps, Conv1dOps, LSTMOps):
    def __init__(self, config: FxpArithmetic) -> None:
        self.config = config
        self._half_lsb = torch.tensor(
            0.5 * self.config._config.minimum_step_as_rational
        )

    def _clamp(self, a: torch.Tensor) -> torch.Tensor:
        return torch.clamp(
            input=a,
            min=self.config.minimum_as_rational,
            max=self.config.maximum_as_rational,
        )

    def _cut(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, CutToFixedPoint.apply(a, self.config))

    def _floor(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, FloorToFixedPoint.apply(a, self.config))

    def _round(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, RoundToFixedPoint.apply(a, self.config))

    def _stochastic_round(self, a: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, StochasticRoundToFixedPoint.apply(a, self.config))

    def round(self, a: torch.Tensor) -> torch.Tensor:
        return self._round(self._clamp(a))

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.add(a, b)

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)

    def mul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mul(a, b)

    def quantize(self, a: torch.Tensor) -> torch.Tensor:
        return self._floor(self._clamp(self.add(a, self._half_lsb)))

    def quantize_truncate(self, a: torch.Tensor) -> torch.Tensor:
        return self._floor(self._clamp(a))

    def quantize_stochastic(self, a: torch.Tensor) -> torch.Tensor:
        return self._stochastic_round(self._clamp(a))

    def twos_scaling(self, a: torch.Tensor) -> torch.Tensor:
        return torch.pow(2, a)

    def get_exponent(self, a: torch.Tensor) -> torch.Tensor:
        return torch.round(torch.log2(torch.abs(a)))
