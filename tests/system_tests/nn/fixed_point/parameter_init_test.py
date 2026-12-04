import pytest
import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.parameter_init import (
    initialize_parameters,
    is_blocked,
)
from elasticai.creator.nn.fixed_point import (
    Linear,
    MathOperations,
)


def operations(total_bits: int, frac_bits: int) -> MathOperations:
    params = FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
    return MathOperations(config=FxpArithmetic(params))


def network(total_bits: int, frac_bits: int) -> torch.nn.Sequential:
    def linear(in_features: int, out_features: int) -> Linear:
        return Linear(
            in_features=in_features,
            out_features=out_features,
            total_bits=total_bits,
            frac_bits=frac_bits,
        )

    return torch.nn.Sequential(linear(784, 64), linear(64, 32), linear(32, 10))


def test_init_parameter_uses_lsb_bound_for_large_fan_in() -> None:
    ops = operations(total_bits=3, frac_bits=2)
    param = torch.empty(10_000)
    ops.init_parameter(param, fan_in=784, min_steps=1.0)
    assert ops.lsb == 0.25
    assert param.abs().max() <= 0.25
    assert param.abs().max() > 0.2


def test_init_parameter_default_bound_without_min_steps() -> None:
    ops = operations(total_bits=8, frac_bits=4)
    param = torch.empty(10_000)
    ops.init_parameter(param, fan_in=100)
    assert param.abs().max() <= 0.1
    assert param.abs().max() > 0.09


def test_init_parameter_bound_is_limited_to_maximum() -> None:
    ops = operations(total_bits=3, frac_bits=2)
    param = torch.empty(10_000)
    ops.init_parameter(param, fan_in=4, min_steps=10.0)
    assert param.abs().max() <= 0.75


def test_blocked_layer_is_initialized_again() -> None:
    torch.manual_seed(0)
    model = network(total_bits=3, frac_bits=2)
    first = model[0].weight.detach().clone()
    assert is_blocked(model[0], model[1])

    with pytest.warns(UserWarning, match="layer '0'"):
        changed = initialize_parameters(model)

    assert changed == ["1"]
    assert not is_blocked(model[0], model[1])
    assert not is_blocked(model[1], model[2])
    assert torch.equal(model[0].weight, first)
