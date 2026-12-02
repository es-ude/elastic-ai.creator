import pytest
import torch

from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear, ReLU, Tanh
from elasticai.creator_plugins.mlp_engine.model import (
    Autoencoder,
    sequential_parameters,
    step_function,
)


def linear(in_features: int, out_features: int, frac_bits: int = 5) -> Linear:
    return Linear(
        in_features=in_features,
        out_features=out_features,
        total_bits=8,
        frac_bits=frac_bits,
    )


def test_autoencoder_has_the_layers_of_the_bachelor_thesis() -> None:
    model = Autoencoder()

    assert [type(m) for m in model.encoder] == [Linear, Tanh, Linear, Tanh, Linear]
    encoded, decoded = model(torch.zeros(2, 32))
    assert encoded.shape == (2, 3)
    assert decoded.shape == (2, 32)


def test_parameters_of_the_encoder() -> None:
    model = Autoencoder()

    params = sequential_parameters(model.encoder, num_mult=4)

    assert params["LAYER_DIMS"] == [32, 20, 14, 3]
    assert params["LAYER_ACT"] == [True, True, False]
    assert len(params["PARAMS"]) == 999
    assert params["ACC_WIDTH"] == 16
    assert params["ACT"] == step_function(model.encoder[1], 8, 5)


def test_memory_holds_bias_then_weights_per_layer() -> None:
    sequential = Sequential(linear(2, 1))
    with torch.no_grad():
        sequential[0].bias.fill_(0.5)
        sequential[0].weight.copy_(torch.tensor([[0.25, -1.0]]))

    assert sequential_parameters(sequential)["PARAMS"] == [16, 8, -32]


def test_first_activation_is_used_for_the_whole_network() -> None:
    sequential = Sequential(
        linear(3, 2), ReLU(total_bits=8), linear(2, 2), Tanh(8, 5, num_steps=256)
    )

    params = sequential_parameters(sequential)

    assert params["LAYER_ACT"] == [True, True]
    assert params["ACT"] == step_function(ReLU(total_bits=8), 8, 5)


def test_activation_can_be_replaced() -> None:
    sequential = Sequential(linear(3, 2), ReLU(total_bits=8))

    params = sequential_parameters(sequential, activation=([0], [1, 2]))

    assert params["ACT"] == ([0], [1, 2])


@pytest.mark.parametrize(
    "modules, match",
    [
        ([ReLU(total_bits=8), linear(3, 2)], "start with a Linear"),
        ([linear(3, 2), ReLU(total_bits=8), ReLU(total_bits=8)], "Only one"),
        ([linear(3, 2), linear(3, 2)], "in_features"),
        ([linear(3, 2), linear(2, 2, frac_bits=4)], "same fixed-point format"),
    ],
)
def test_rejects_unsupported_sequentials(modules: list, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sequential_parameters(Sequential(*modules))
