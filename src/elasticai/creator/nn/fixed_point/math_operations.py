import math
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

    @property
    def lsb(self) -> float:
        """Value of one step of the fixed-point format."""
        return self.config.config.minimum_step_as_rational

    def init_parameter(
        self,
        param: torch.Tensor,
        fan_in: int,
        min_steps: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Fill param in place with values from U(-bound, bound).

        bound = max(1 / sqrt(fan_in), min_steps * LSB), at most the largest
        value of the format. With min_steps = 0 this is the default bound of
        torch.nn.Linear and torch.nn.Conv1d. With min_steps > 0.5 a part of the
        values is not rounded to zero by quantize.
        """
        bound = max(1.0 / math.sqrt(fan_in), min_steps * self.lsb)
        bound = min(bound, self.config.maximum_as_rational)
        with torch.no_grad():
            param.uniform_(-bound, bound, generator=generator)
        return param

    def twos_scaling(self, a: torch.Tensor) -> torch.Tensor:
        return torch.pow(2, a)

    def get_exponent(self, a: torch.Tensor) -> torch.Tensor:
        return torch.round(torch.log2(torch.abs(a)))
