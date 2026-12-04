import warnings
from typing import Any

import pytest
import torch

from elasticai.creator.base_modules.conv1d import Conv1d
from elasticai.creator.base_modules.conv2d import Conv2d
from elasticai.creator.base_modules.linear import Linear
from elasticai.creator.base_modules.parameter_init import (
    initialize_parameters,
    is_blocked,
    quantized_layers,
    warn_zero_weights,
    zero_weight_layers,
)


class StepOperations:
    def __init__(self, step: float) -> None:
        self.step = step

    def quantize(self, a: torch.Tensor) -> torch.Tensor:
        return torch.round(a / self.step) * self.step

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a @ b

    def init_parameter(
        self,
        param: torch.Tensor,
        fan_in: int,
        min_steps: float = 0.0,
        generator: Any = None,
    ) -> torch.Tensor:
        bound = max(fan_in**-0.5, min_steps * self.step)
        with torch.no_grad():
            param.uniform_(-bound, bound, generator=generator)
        return param


def network(step: float) -> torch.nn.Sequential:
    def linear(in_features: int, out_features: int) -> Linear:
        return Linear(
            in_features=in_features,
            out_features=out_features,
            mathops=StepOperations(step),
            bias=True,
        )

    return torch.nn.Sequential(linear(400, 100), linear(100, 8), linear(8, 4))


def test_layers_without_init_parameter_are_ignored() -> None:
    class OnlyQuantize:
        def quantize(self, a: torch.Tensor) -> torch.Tensor:
            return a

    layer = torch.nn.Linear(2, 2)
    layer._mathops = OnlyQuantize()  # type: ignore[attr-defined]
    assert quantized_layers(torch.nn.Sequential(layer)) == []


def test_blocked_network_is_detected_and_repaired() -> None:
    torch.manual_seed(0)
    model = network(step=0.25)
    assert is_blocked(model[0], model[1])

    with pytest.warns(UserWarning):
        changed = initialize_parameters(model)

    assert changed == ["1"]
    assert not is_blocked(model[0], model[1])
    assert not is_blocked(model[1], model[2])


def test_network_with_fine_grid_is_unchanged() -> None:
    torch.manual_seed(0)
    model = network(step=0.001)
    before = [p.detach().clone() for p in model.parameters()]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert initialize_parameters(model) == []
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_error_if_layer_stays_blocked() -> None:
    torch.manual_seed(0)
    model = network(step=0.25)
    with pytest.raises(RuntimeError, match="still zero"):
        initialize_parameters(model, min_steps=0.51, max_tries=0)


def test_zero_weight_layers_are_found() -> None:
    torch.manual_seed(0)
    model = network(step=0.25)
    assert zero_weight_layers(model) == ["0", "1"]


def test_warning_for_each_layer_with_zero_weights() -> None:
    torch.manual_seed(0)
    model = network(step=0.25)
    with pytest.warns(UserWarning, match="layer '0'") as record:
        names = warn_zero_weights(model)
    assert names == ["0", "1"]
    assert len(record) == 2


def test_no_warning_for_fine_grid() -> None:
    model = network(step=0.001)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert warn_zero_weights(model) == []


def test_initialize_parameters_warns_for_remaining_zero_layer() -> None:
    torch.manual_seed(0)
    model = network(step=0.25)
    with pytest.warns(UserWarning, match="layer '0'"):
        initialize_parameters(model)


def test_linear_warns_at_construction_if_all_weights_are_zero() -> None:
    with pytest.warns(UserWarning, match="Linear"):
        Linear(in_features=400, out_features=4, mathops=StepOperations(0.25), bias=True)


def test_conv_layers_warn_at_construction_if_all_weights_are_zero() -> None:
    with pytest.warns(UserWarning, match="Conv1d"):
        Conv1d(
            mathops=StepOperations(0.25), in_channels=100, out_channels=4, kernel_size=4
        )
    with pytest.warns(UserWarning, match="Conv2d"):
        Conv2d(
            mathops=StepOperations(0.25), in_channels=100, out_channels=4, kernel_size=2
        )


def test_layer_does_not_warn_at_construction_for_fine_grid() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Linear(
            in_features=400, out_features=4, mathops=StepOperations(0.001), bias=True
        )
