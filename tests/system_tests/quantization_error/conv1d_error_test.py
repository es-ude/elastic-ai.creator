from typing import cast

import pytest
import torch
from torch.nn.functional import conv1d

import elasticai.creator.nn.fixed_point as nn_fxp
from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from tests.system_tests.quantization_error.error_stats import (
    ErrorStats,
    RecordProperty,
    assert_no_saturation,
    assert_within_bound,
    error_in_lsb,
    random_tensor,
    randomize,
)

BIT_WIDTHS = [(8, 4), (12, 8), (16, 12)]
BATCH_SIZE = 64
IN_CHANNELS = 2
OUT_CHANNELS = 3
KERNEL_SIZE = 3
SIGNAL_LENGTH = 16
MEAN_LIMIT_LSB = 0.25


def conv_bound_in_lsb(
    x_quantized: torch.Tensor, weight: torch.Tensor, bias: bool
) -> torch.Tensor:
    """Worst case error of each output value of a quantized convolution.

    Rounding of weights, inputs, bias and output is off by half an LSB at most.
    Uses w_q * x_q - w * x = (w_q - w) * x_q + w * (x_q - x).
    """
    inputs = conv1d(x_quantized.abs(), torch.ones_like(weight))
    weights = conv1d(torch.ones_like(x_quantized), weight.abs())
    return 0.5 * (inputs + weights + int(bias) + 1)


def bias_offset_in_lsb(bias: torch.Tensor | None, params: FxpParams) -> torch.Tensor:
    """Constant error per output channel which is caused by rounding the bias."""
    if bias is None:
        return torch.zeros(OUT_CHANNELS, dtype=torch.float64)
    operations = nn_fxp.MathOperations(FxpArithmetic(params))
    return error_in_lsb(operations.quantize(bias), bias, params)


def fold_batch_norm(
    conv: torch.nn.Conv1d, batch_norm: torch.nn.BatchNorm1d
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight and bias of the single convolution which the hardware computes."""
    running_mean = cast(torch.Tensor, batch_norm.running_mean)
    running_var = cast(torch.Tensor, batch_norm.running_var)
    scale = batch_norm.weight / torch.sqrt(running_var + batch_norm.eps)
    conv_bias = 0.0 if conv.bias is None else conv.bias
    bias = scale * (conv_bias - running_mean) + batch_norm.bias
    return scale.view(-1, 1, 1) * conv.weight, bias


def assert_unbiased(
    error: torch.Tensor, offset: torch.Tensor, record_property: RecordProperty
) -> None:
    """Apart from the bias offset the rounding errors have to cancel out on average.

    Truncating instead of rounding the output would shift the mean by -0.5 LSB.
    """
    stats = ErrorStats.from_error(error - offset.view(1, -1, 1))
    stats.report("output_without_bias_offset", record_property)
    assert abs(stats.mean) < MEAN_LIMIT_LSB, str(stats)


@pytest.mark.parametrize("total_bits, frac_bits", BIT_WIDTHS)
@pytest.mark.parametrize("bias", [True, False])
def test_conv1d_error_against_torch(
    total_bits: int, frac_bits: int, bias: bool, record_property: RecordProperty
) -> None:
    params = FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    operations = nn_fxp.MathOperations(FxpArithmetic(params))
    generator = torch.Generator().manual_seed(0)
    reference = torch.nn.Conv1d(
        IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, bias=bias, dtype=torch.float64
    )
    for parameter in reference.parameters():
        randomize(parameter, -1.0, 1.0, generator)
    layer = nn_fxp.Conv1d(
        total_bits=total_bits,
        frac_bits=frac_bits,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        signal_length=SIGNAL_LENGTH,
        kernel_size=KERNEL_SIZE,
        bias=bias,
    ).double()
    layer.load_state_dict(reference.state_dict())
    x = random_tensor((BATCH_SIZE, IN_CHANNELS, SIGNAL_LENGTH), 1.0, generator)

    with torch.no_grad():
        x_quantized = operations.quantize(x)
        actual = layer(x_quantized)
        expected = reference(x)
        bound = conv_bound_in_lsb(x_quantized, reference.weight, bias)
        offset = bias_offset_in_lsb(reference.bias, params)

    assert_no_saturation(expected, bound, params)
    error = error_in_lsb(actual, expected, params)
    assert_within_bound("output", error, bound, record_property)
    assert_unbiased(error, offset, record_property)


@pytest.mark.parametrize("total_bits, frac_bits", BIT_WIDTHS)
@pytest.mark.parametrize("bias", [True, False])
def test_batch_normed_conv1d_error_against_torch(
    total_bits: int, frac_bits: int, bias: bool, record_property: RecordProperty
) -> None:
    params = FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    operations = nn_fxp.MathOperations(FxpArithmetic(params))
    generator = torch.Generator().manual_seed(0)
    conv = torch.nn.Conv1d(
        IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, bias=bias, dtype=torch.float64
    )
    batch_norm = torch.nn.BatchNorm1d(OUT_CHANNELS, dtype=torch.float64)
    for parameter in conv.parameters():
        randomize(parameter, -0.5, 0.5, generator)
    randomize(batch_norm.weight, 0.5, 1.0, generator)
    randomize(batch_norm.bias, -0.5, 0.5, generator)
    randomize(batch_norm.running_mean, -0.5, 0.5, generator)
    randomize(batch_norm.running_var, 0.5, 2.0, generator)
    reference = torch.nn.Sequential(conv, batch_norm).eval()
    layer = nn_fxp.BatchNormedConv1d(
        total_bits=total_bits,
        frac_bits=frac_bits,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        signal_length=SIGNAL_LENGTH,
        kernel_size=KERNEL_SIZE,
        bias=bias,
    ).double()
    layer._conv1d.load_state_dict(conv.state_dict())
    layer._batch_norm.load_state_dict(batch_norm.state_dict())
    layer.eval()
    x = random_tensor((BATCH_SIZE, IN_CHANNELS, SIGNAL_LENGTH), 1.0, generator)

    with torch.no_grad():
        x_quantized = operations.quantize(x)
        actual = layer(x_quantized)
        expected = reference(x)
        folded_weight, folded_bias = fold_batch_norm(conv, batch_norm)
        bound = conv_bound_in_lsb(x_quantized, folded_weight, bias=True)
        offset = bias_offset_in_lsb(folded_bias, params)

    assert_no_saturation(expected, bound, params)
    error = error_in_lsb(actual, expected, params)
    assert_within_bound("output", error, bound, record_property)
    assert_unbiased(error, offset, record_property)
