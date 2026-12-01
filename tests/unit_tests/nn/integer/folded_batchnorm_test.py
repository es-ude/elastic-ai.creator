import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.elasticai.creator.nn.integer.conv1dbn import Conv1dBN


@pytest.fixture
def training_layers():
    torch.manual_seed(0)
    conv = nn.Conv1d(4, 7, kernel_size=3, padding=1)
    bn = nn.BatchNorm1d(7)
    layer = _make_layer(4, 7, 3, 32, (8, 16))
    layer.conv1d.load_state_dict(conv.state_dict())
    layer.bn1d.load_state_dict(bn.state_dict())
    return layer.train(), nn.Sequential(conv, bn).train()


@pytest.fixture
def float_folding_case():
    torch.manual_seed(42)
    inputs = torch.randn(4, 3, 32)
    layer = _make_layer(3, 5, 3, 32, (8, 16)).eval()
    with torch.no_grad():
        layer.conv1d.weight.copy_(torch.randn_like(layer.conv1d.weight))
        layer.conv1d.bias.copy_(torch.randn_like(layer.conv1d.bias))
        layer.bn1d.weight.copy_(torch.randn_like(layer.bn1d.weight))
        layer.bn1d.bias.copy_(torch.randn_like(layer.bn1d.bias))
        layer.bn1d.running_mean.copy_(torch.randn_like(layer.bn1d.running_mean))
        layer.bn1d.running_var.copy_(torch.rand_like(layer.bn1d.running_var) + 0.5)
    return layer, inputs


def _copy_conv_and_batchnorm(layer):
    conv = nn.Conv1d(
        layer.conv1d.in_channels,
        layer.conv1d.out_channels,
        kernel_size=layer.conv1d.kernel_size,
        padding=layer.conv1d.padding,
    )
    bn = nn.BatchNorm1d(layer.conv1d.out_channels)
    conv.load_state_dict(layer.conv1d.state_dict())
    bn.load_state_dict(layer.bn1d.state_dict())
    return nn.Sequential(conv, bn)


def _make_layer(in_channels, out_channels, kernel_size, length, quant_bits):
    return Conv1dBN(
        name="conv_bn",
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        seq_len=length,
        padding=1,
        quant_bits=quant_bits,
        device="cpu",
    )


def _make_quantized_folding_layer(in_channels, out_channels, kernel_size, length, bits):
    layer = _make_layer(in_channels, out_channels, kernel_size, length, bits).eval()
    with torch.no_grad():
        layer.bn1d.running_mean.copy_(torch.randn(out_channels))
        layer.bn1d.running_var.copy_(torch.rand(out_channels) + 0.5)
        layer.bn1d.weight.copy_(torch.randn(out_channels) + 1.0)
        layer.bn1d.bias.copy_(torch.randn(out_channels))
    return layer


def _expected_quantized_bias(layer, fused_bias, accumulator_width):
    bias_scale = layer.inputs_QParams.scale_factor * layer.weight_QParams.scale_factor
    limit = 2 ** (accumulator_width - 1) - 1
    return (fused_bias.double() / bias_scale).round().clamp(-limit, limit)


def _expected_quantized_output(layer, input_codes, fused_weight, bias_codes):
    weight_params = layer.weight_QParams
    weight_scale = weight_params.scale_factor
    input_scale = layer.inputs_QParams.scale_factor
    weight_codes = (fused_weight / weight_scale + weight_params.zero_point).round()
    weight_codes = (
        weight_codes.clamp(
            weight_params.min_quant.item(), weight_params.max_quant.item()
        )
        - weight_params.zero_point
    )
    inputs = (
        input_codes.to(torch.float64) - layer.inputs_QParams.zero_point
    ) * input_scale
    outputs = F.conv1d(
        inputs,
        weight_codes.to(torch.float64) * weight_scale,
        bias_codes * (input_scale * weight_scale),
        padding=layer.padding,
    )
    output_params = layer.outputs_QParams
    return output_params.dequantize(output_params.quantize(outputs))


def test_conv1dbn_matches_pytorch_bn(training_layers):
    layer, reference = training_layers
    for _ in range(20):
        inputs = torch.randn(8, 4, 32)
        torch.testing.assert_close(
            layer(inputs, enable_simquant=False),
            reference(inputs),
            rtol=1e-5,
            atol=1e-5,
        )

    torch.testing.assert_close(
        layer.bn1d.running_mean, reference[1].running_mean, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        layer.bn1d.running_var, reference[1].running_var, rtol=1e-5, atol=1e-5
    )


def test_conv1dbn_fold_bn(float_folding_case):
    layer, inputs = float_folding_case
    weight, bias = layer._fold_bn()
    with torch.no_grad():
        expected = layer.bn1d(layer.conv1d(inputs))
        actual = F.conv1d(
            inputs,
            weight,
            bias,
            stride=layer.conv1d.stride,
            padding=layer.conv1d.padding,
            dilation=layer.conv1d.dilation,
            groups=layer.conv1d.groups,
        )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def _reference_bias_codes(layer, fused_bias, accumulator_width):
    bias_scale = layer.inputs_QParams.scale_factor * layer.weight_QParams.scale_factor
    limit = 2 ** (accumulator_width - 1) - 1
    return (fused_bias.double() / bias_scale).round().clamp(-limit, limit)


def _reference_quantized_output(layer, input_codes, fused_weight, bias_codes):
    weight_params = layer.weight_QParams
    weight_scale = weight_params.scale_factor
    input_scale = layer.inputs_QParams.scale_factor
    weight_codes = (fused_weight / weight_scale + weight_params.zero_point).round()
    weight_codes = (
        weight_codes.clamp(
            weight_params.min_quant.item(), weight_params.max_quant.item()
        )
        - weight_params.zero_point
    )
    inputs = (
        input_codes.to(torch.float64) - layer.inputs_QParams.zero_point
    ) * input_scale
    outputs = F.conv1d(
        inputs,
        weight_codes.to(torch.float64) * weight_scale,
        bias_codes * (input_scale * weight_scale),
        padding=layer.padding,
    )
    output_params = layer.outputs_QParams
    return output_params.dequantize(output_params.quantize(outputs))


@pytest.fixture(
    params=[
        (4, 3, 5, 32, 3, 8, 8, 42),  # Original configuration
        (1, 1, 1, 16, 3, 8, 8, 43),  # Minimal channels and batch
        (2, 4, 8, 64, 5, 8, 8, 69),  # Larger kernel and sequence
        (8, 3, 6, 32, 3, 4, 8, 100),  # Lower precision
        (4, 8, 16, 128, 3, 8, 8, 2),  # Larger model
        (2, 3, 5, 32, 3, 14, 8, 25),  # Higher precision
        (2, 3, 5, 32, 3, 8, 16, 25),  # 16-bit activation
    ],
)
def folding_case(request):
    (
        batch,
        in_channels,
        out_channels,
        length,
        kernel,
        weight_bits,
        activation_bits,
        seed,
    ) = request.param
    torch.manual_seed(seed)
    layer = _make_quantized_folding_layer(
        in_channels, out_channels, kernel, length, (weight_bits, activation_bits)
    )
    reference = _copy_conv_and_batchnorm(layer).eval()
    inputs = torch.randn(batch, in_channels, length)
    width = min(
        32, weight_bits + activation_bits + 2 + (in_channels * kernel - 1).bit_length()
    )
    return layer, reference, inputs, width


@pytest.fixture
def calibrated_folding_case(folding_case):
    layer, _, inputs, width = folding_case
    with torch.no_grad():
        layer.inputs_QParams.update_quant_params(inputs)
        outputs = layer(inputs, enable_simquant=False)
        layer.outputs_QParams.update_quant_params(outputs)
        layer.precompute()
    return layer, inputs, width


@torch.no_grad()
def test_conv1dbn_float_output_matches_pytorch(folding_case):
    layer, reference, inputs, _ = folding_case
    expected = reference(inputs)
    layer.inputs_QParams.update_quant_params(inputs)
    actual = layer(inputs, enable_simquant=False)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_conv1dbn_folded_bias_uses_accumulator_scale(calibrated_folding_case):
    layer, _, width = calibrated_folding_case
    _, fused_bias = layer._fold_bn()
    expected = _reference_bias_codes(layer, fused_bias, width)

    assert layer.accumulator_width == width
    torch.testing.assert_close(layer.q_fused_bias, expected.to(torch.int32))


@torch.no_grad()
def test_conv1dbn_quantized_output_matches_folded_reference(calibrated_folding_case):
    layer, inputs, width = calibrated_folding_case
    input_codes = layer.inputs_QParams.quantize(inputs).to(torch.int32)
    actual = layer.outputs_QParams.dequantize(layer.int_forward(input_codes))

    fused_weight, fused_bias = layer._fold_bn()
    bias_codes = _reference_bias_codes(layer, fused_bias, width)
    expected = _reference_quantized_output(layer, input_codes, fused_weight, bias_codes)
    # This tolerance is empirical.
    assert (actual - expected).abs().mean() < 0.05
