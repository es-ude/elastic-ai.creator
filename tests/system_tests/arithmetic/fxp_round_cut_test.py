from typing import cast

import pytest
import torch

from elasticai.creator.arithmetic import (
    FxpArithmetic,
    FxpParams,
)
from elasticai.creator.nn.fixed_point.fxp_round_cut import (
    CutToFixedPoint,
    FloorToFixedPoint,
    HardwareRoundToFixedPoint,
    RoundToFixedPoint,
    StochasticRoundToFixedPoint,
)
from tests.tensor_test_case import assertTensorEqual


def round_to_fxp(inputs: list[float] | torch.Tensor) -> torch.Tensor:
    if isinstance(inputs, list):
        inputs = torch.tensor(inputs)
    return cast(
        torch.Tensor,
        RoundToFixedPoint.apply(
            inputs, FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
        ),
    )


def cut_to_fxp(inputs: list[float] | torch.Tensor) -> torch.Tensor:
    if isinstance(inputs, list):
        inputs = torch.tensor(inputs)
    return cast(
        torch.Tensor,
        CutToFixedPoint.apply(
            inputs, FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
        ),
    )


def floor_to_fxp(inputs: list[float] | torch.Tensor) -> torch.Tensor:
    if isinstance(inputs, list):
        inputs = torch.tensor(inputs)
    return cast(
        torch.Tensor,
        FloorToFixedPoint.apply(
            inputs, FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
        ),
    )


@pytest.mark.parametrize(
    "val_in, val_out",
    [(1.75, 1.75), (-2.0, -2.0), (-1.3, -1.25), (0.1, 0.0), (1.6, 1.5)],
)
def test_round_integer(val_in: float, val_out: float) -> None:
    assertTensorEqual(
        expected=round_to_fxp([val_in]),
        actual=[val_out],
    )


@pytest.mark.parametrize("val_in, val_out", [(-2.5, -2.0), (2.0, 1.75)])
def test_round_saturates(val_in: float, val_out: float) -> None:
    assertTensorEqual(expected=round_to_fxp([val_in]), actual=[val_out])


@pytest.mark.parametrize(
    "val_in, val_out",
    [(1.75, 1.75), (-1.55, -1.5), (-1.3, -1.25), (0.1, 0.0), (1.6, 1.5)],
)
def test_cut_integer(val_in: float, val_out: float) -> None:
    assertTensorEqual(
        expected=cut_to_fxp([val_in]),
        actual=[val_out],
    )


@pytest.mark.parametrize("val_in, val_out", [(-2.5, -2.0), (2.0, 1.75)])
def test_cut_saturates(val_in: float, val_out: float) -> None:
    assertTensorEqual(expected=cut_to_fxp([val_in]), actual=[val_out])


@pytest.mark.parametrize(
    "val_in, val_out",
    [(1.75, 1.75), (-1.55, -1.75), (-1.3, -1.5), (0.1, 0.0), (1.6, 1.5)],
)
def test_floor_integer(val_in: float, val_out: float) -> None:
    assertTensorEqual(
        expected=floor_to_fxp([val_in]),
        actual=[val_out],
    )


@pytest.mark.parametrize("val_in, val_out", [(-2.5, -2.0), (2.0, 1.75)])
def test_floor_saturates(val_in: float, val_out: float) -> None:
    assertTensorEqual(expected=floor_to_fxp([val_in]), actual=[val_out])


@pytest.mark.parametrize(
    "val_in, val_out", [(-2.5, -2.0), (-2.01, -2.0), (1.76, 1.75), (2.0, 1.75)]
)
def test_stochastic_round_saturates(val_in: float, val_out: float) -> None:
    config = FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
    result = StochasticRoundToFixedPoint.apply(torch.tensor([val_in]), config)
    assertTensorEqual(expected=result, actual=[val_out])


@pytest.mark.parametrize(
    "function",
    [
        RoundToFixedPoint,
        CutToFixedPoint,
        FloorToFixedPoint,
        StochasticRoundToFixedPoint,
    ],
)
def test_gradient_is_zero_outside_of_the_range(
    function: type[torch.autograd.Function],
) -> None:
    config = FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
    x = torch.tensor([-2.5, -2.0, 0.1, 1.75, 2.0], requires_grad=True)
    cast(torch.Tensor, function.apply(x, config)).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize(
    "val_in, val_out",
    [
        (0.1, 0.0),
        (0.125, 0.25),
        (0.37, 0.25),
        (-0.125, 0.0),
        (-0.375, -0.25),
        (1.7, 1.75),
        (5.0, 1.75),
        (-5.0, -2.0),
    ],
)
def test_hardware_round_rounds_half_up_and_saturates(
    val_in: float, val_out: float
) -> None:
    config = FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
    result = HardwareRoundToFixedPoint.apply(torch.tensor([val_in]), config)
    assertTensorEqual(expected=result, actual=[val_out])


def test_hardware_round_gradient_is_zero_if_shifted_input_is_out_of_range() -> None:
    config = FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
    x = torch.tensor([-2.2, -2.1, 1.6, 1.7], requires_grad=True)
    cast(torch.Tensor, HardwareRoundToFixedPoint.apply(x, config)).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0.0, 1.0, 1.0, 0.0]


def test_stochastic_round_without_noise_equals_hardware_round() -> None:
    config = FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
    x = torch.arange(-80, 81) / 32
    actual = StochasticRoundToFixedPoint.apply(x, config, 0.0)
    expected = HardwareRoundToFixedPoint.apply(x, config)
    assert torch.equal(cast(torch.Tensor, actual), cast(torch.Tensor, expected))
