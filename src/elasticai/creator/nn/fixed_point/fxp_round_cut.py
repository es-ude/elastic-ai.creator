from typing import Any

import torch

from elasticai.creator.arithmetic import (
    FxpArithmetic,
)


class RoundToFixedPoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FixedPointConfig)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]
        # false positive from mypy
        fxp_ints = config.round_to_integer(x)  # type: ignore
        out_of_bounds = fxp_ints[config.integer_out_of_bounds(fxp_ints)]
        if torch.any(out_of_bounds):
            raise ValueError("Cannot quantize tensor. Values out of bounds.")

        return config.as_rational(fxp_ints)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return *grad_outputs, None


class CutToFixedPoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FixedPointConfig)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]

        # false positive from mypy
        fxp_ints = config.cut_as_integer(x)  # type: ignore
        out_of_bounds = config.integer_out_of_bounds(fxp_ints)
        if torch.any(out_of_bounds):
            raise ValueError("Cannot quantize tensor. Values out of bounds.")

        return config.as_rational(fxp_ints)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return *grad_outputs, None


class FloorToFixedPoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FixedPointConfig)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]

        # false positive from mypy
        fxp_ints = (x / config.config.minimum_step_as_rational).floor()  # type: ignore
        out_of_bounds = config.integer_out_of_bounds(fxp_ints)
        if torch.any(out_of_bounds):
            raise ValueError("Cannot quantize tensor. Values out of bounds.")

        return fxp_ints * config.config.minimum_step_as_rational

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return *grad_outputs, None


class StochasticRoundToFixedPoint(torch.autograd.Function):
    """Rounds up with a probability equal to the distance to the lower step."""

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FxpArithmetic)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]

        below = x < config.minimum_as_rational
        above = x > config.maximum_as_rational
        if torch.any(below | above):
            raise ValueError("Cannot quantize tensor. Values out of bounds.")

        steps = x / config.config.minimum_step_as_rational
        lower = steps.floor()
        fxp_ints = lower + (torch.rand_like(steps) < steps - lower)

        return fxp_ints * config.config.minimum_step_as_rational

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return *grad_outputs, None
