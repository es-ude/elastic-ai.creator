import pytest
import torch

from elasticai.creator.nn.integer.conv1dbn import Conv1dBN


def train(layer, inputs: torch.Tensor) -> None:
    layer.train()
    for _ in range(3):
        layer(inputs)
    layer.eval()


def max_error_in_steps(layer, q_outputs: torch.Tensor, expected: torch.Tensor) -> float:
    dequantized = layer.outputs_QParams.dequantize(q_outputs)
    step = layer.outputs_QParams.scale_factor
    return round(float(((dequantized - expected).abs() / step).max()), 3)


@pytest.fixture
def inputs() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(4, 2, 8)  # (batch, in_channels, seq_len)


def make_layer(bias: bool) -> Conv1dBN:
    torch.manual_seed(0)
    return Conv1dBN(
        name="conv1dbn_0",
        in_channels=2,
        out_channels=3,
        kernel_size=3,
        padding=0,
        seq_len=8,
        quant_bits=8,
        bias=bias,
        device="cpu",
    )


@pytest.mark.parametrize("bias", [True, False])
def test_conv_bias_parameter_follows_option(bias) -> None:
    assert (make_layer(bias).conv1d.bias is not None) == bias


@pytest.mark.parametrize("bias", [True, False])
def test_int_forward_matches_forward(bias, inputs) -> None:
    layer = make_layer(bias)
    train(layer, inputs)
    layer.precompute()

    q_outputs = layer.int_forward(layer.inputs_QParams.quantize(inputs))

    assert q_outputs.shape == (4, 3, 6)
    assert max_error_in_steps(layer, q_outputs, layer(inputs).detach()) <= 1


@pytest.mark.parametrize("bias", [True, False])
def test_creates_design_with_bias_rom(bias, inputs) -> None:
    layer = make_layer(bias)
    train(layer, inputs)
    layer.precompute()
    layer.int_forward(layer.inputs_QParams.quantize(inputs))

    design = layer.create_design("conv1dbn_0")

    assert len(design._bias) == 3
