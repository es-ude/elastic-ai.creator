from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch

from elasticai.creator.arithmetic import FxpParams

RecordProperty = Callable[[str, object], None]


@dataclass(frozen=True)
class ErrorStats:
    minimum: float
    maximum: float
    mean: float
    mean_abs: float

    @classmethod
    def from_error(cls, error: torch.Tensor) -> "ErrorStats":
        return cls(
            minimum=error.min().item(),
            maximum=error.max().item(),
            mean=error.mean().item(),
            mean_abs=error.abs().mean().item(),
        )

    def __str__(self) -> str:
        return ", ".join(
            f"{name}={value:+.3f} LSB" for name, value in asdict(self).items()
        )

    def report(self, name: str, record_property: RecordProperty) -> None:
        for key, value in asdict(self).items():
            record_property(f"{name}_{key}_lsb", value)
        print(f"{name}: {self}")


def error_in_lsb(
    actual: torch.Tensor, reference: torch.Tensor, params: FxpParams
) -> torch.Tensor:
    return (actual - reference) / params.minimum_step_as_rational


def assert_within_bound(
    name: str,
    error: torch.Tensor,
    bound: torch.Tensor,
    record_property: RecordProperty,
) -> None:
    """Checks min and max error and each single value against its worst case bound.

    The error must take both signs, otherwise the stimuli do not exercise the
    quantization.
    """
    stats = ErrorStats.from_error(error)
    stats.report(name, record_property)
    largest_bound = bound.max().item()

    assert stats.minimum >= -largest_bound, f"{name}: {stats}"
    assert stats.maximum <= largest_bound, f"{name}: {stats}"
    excess = (error.abs() - bound).max().item()
    assert excess <= 1e-6, f"{name}: bound exceeded by {excess} LSB, {stats}"
    assert stats.minimum < 0 < stats.maximum, f"{name}: {stats}"


def assert_no_saturation(
    reference: torch.Tensor, bound: torch.Tensor, params: FxpParams
) -> None:
    """The bounds only hold if no value is clamped to the fixed point range."""
    largest = reference.abs() + bound * params.minimum_step_as_rational
    assert largest.max().item() < params.maximum_as_rational


def randomize(
    tensor: torch.Tensor, low: float, high: float, generator: torch.Generator
) -> None:
    with torch.no_grad():
        tensor.uniform_(low, high, generator=generator)


def random_tensor(
    shape: tuple[int, ...], limit: float, generator: torch.Generator
) -> torch.Tensor:
    values = torch.empty(shape, dtype=torch.float64)
    randomize(values, -limit, limit, generator)
    return values
