from typing import Any

import torch

from elasticai.creator.arithmetic import (
    FxpArithmetic,
)


class _SaturatingFunction(torch.autograd.Function):
    """Saturates the input to the range of the config before it is quantized.

    The gradient is passed straight through inside of the range and is zero outside
    of it, like the one of torch.clamp.
    """

    @staticmethod
    def _saturate(ctx: Any, x: torch.Tensor, config: FxpArithmetic) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.bounds = (config.minimum_as_rational, config.maximum_as_rational)
        return x.clamp(*ctx.bounds)

    @staticmethod
    def _saturated_gradient(ctx: Any, gradient: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        minimum, maximum = ctx.bounds
        return gradient.masked_fill((x < minimum) | (x > maximum), 0)


class RoundToFixedPoint(_SaturatingFunction):
    """Saturates and rounds to the nearest step, ties to even."""

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FixedPointConfig)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]
        saturated = RoundToFixedPoint._saturate(ctx, x, config)
        fxp_ints = config.round_to_integer(saturated)  # type: ignore
        return config.as_rational(fxp_ints)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return RoundToFixedPoint._saturated_gradient(ctx, grad_outputs[0]), None


class CutToFixedPoint(_SaturatingFunction):
    """Saturates and rounds towards zero."""

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FixedPointConfig)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]
        saturated = CutToFixedPoint._saturate(ctx, x, config)
        fxp_ints = config.cut_as_integer(saturated)  # type: ignore
        return config.as_rational(fxp_ints)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return CutToFixedPoint._saturated_gradient(ctx, grad_outputs[0]), None


class FloorToFixedPoint(_SaturatingFunction):
    """Saturates and rounds down."""

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FixedPointConfig)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]
        saturated = FloorToFixedPoint._saturate(ctx, x, config)
        step = config.config.minimum_step_as_rational

        return (saturated / step).floor_().mul_(step)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return FloorToFixedPoint._saturated_gradient(ctx, grad_outputs[0]), None


class HardwareRoundToFixedPoint(_SaturatingFunction):
    """Rounds like the hardware: adds 0.5 LSB, saturates and rounds down.

    Ties are rounded up. The gradient is zero if the input plus 0.5 LSB is outside
    of the range.
    """

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) != 2:
            raise TypeError(
                "apply() takes exactly two arguments "
                "(x: torch.Tensor, config: FxpArithmetic)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]
        step = config.config.minimum_step_as_rational
        saturated = HardwareRoundToFixedPoint._saturate(ctx, x + 0.5 * step, config)

        return (saturated / step).floor_().mul_(step)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        gradient = HardwareRoundToFixedPoint._saturated_gradient(ctx, grad_outputs[0])
        return gradient, None


class StochasticRoundToFixedPoint(_SaturatingFunction):
    """Saturates, adds 0.5 LSB and noise and rounds down.

    The noise is uniform in [-strength / 2, strength / 2) LSB with strength between
    0 and 1. With strength 0 the result equals the one of HardwareRoundToFixedPoint.
    With the default strength of 1 the probability to round up is the distance to
    the next lower step in LSB.
    """

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) not in (2, 3):
            raise TypeError(
                "apply() takes two or three arguments "
                "(x: torch.Tensor, config: FxpArithmetic, strength: float)"
            )
        x: torch.Tensor = args[0]
        config: FxpArithmetic = args[1]
        strength: float = args[2] if len(args) == 3 else 1.0
        ctx.num_args = len(args)
        saturated = StochasticRoundToFixedPoint._saturate(ctx, x, config)

        steps = saturated / config.config.minimum_step_as_rational
        lower = steps.floor()
        offset = 0.5 + strength * (torch.rand_like(steps) - 0.5)
        fxp_ints = lower + (steps - lower + offset >= 1)

        return fxp_ints * config.config.minimum_step_as_rational

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        gradient = StochasticRoundToFixedPoint._saturated_gradient(ctx, grad_outputs[0])
        return gradient, *[None] * (ctx.num_args - 1)
