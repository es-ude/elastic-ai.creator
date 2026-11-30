"""Quantization error of the fixed point LSTM.

The fixed point LSTM uses HardSigmoid and HardTanh. Its quantization error is
therefore measured against a floating point LSTM with the same activations. This
reference is checked against torch.nn.LSTM by using Sigmoid and Tanh instead. The
total error against torch.nn.LSTM, which also contains the error of the hard
activations, is only reported.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from torch.nn.functional import linear

import elasticai.creator.nn.fixed_point as nn_fxp
from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn.fixed_point.lstm.layer import (
    FixedPointLSTMWithHardActivations,
)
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
INPUT_SIZE = 2
HIDDEN_SIZE = 3
SEQUENCE_LENGTH = 4

Activation = Callable[[torch.Tensor], torch.Tensor]
State = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Step:
    h_previous: torch.Tensor
    c_previous: torch.Tensor
    i: torch.Tensor
    f: torch.Tensor
    g: torch.Tensor
    o: torch.Tensor
    c: torch.Tensor
    h: torch.Tensor


def hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(0.25 * x + 0.5, 0.0, 1.0)


def hard_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -1.0, 1.0)


def create_torch_lstm(bias: bool, generator: torch.Generator) -> torch.nn.LSTM:
    lstm = torch.nn.LSTM(
        INPUT_SIZE, HIDDEN_SIZE, bias=bias, batch_first=True, dtype=torch.float64
    )
    for parameter in lstm.parameters():
        randomize(parameter, -0.5, 0.5, generator)
    return lstm


def run_float_lstm(
    lstm: torch.nn.LSTM,
    x: torch.Tensor,
    state: State,
    gate: Activation,
    squash: Activation,
) -> list[Step]:
    h, c = state
    bias_ih = lstm.bias_ih_l0 if lstm.bias else None
    bias_hh = lstm.bias_hh_l0 if lstm.bias else None
    steps = []
    for x_t in x.unbind(dim=1):
        z = linear(x_t, lstm.weight_ih_l0, bias_ih) + linear(
            h, lstm.weight_hh_l0, bias_hh
        )
        z_i, z_f, z_g, z_o = z.chunk(4, dim=-1)
        i, f, g, o = gate(z_i), gate(z_f), squash(z_g), gate(z_o)
        c_next = f * c + i * g
        h_next = o * squash(c_next)
        steps.append(Step(h, c, i, f, g, o, c_next, h_next))
        h, c = h_next, c_next
    return steps


def create_fixed_point_lstm(
    reference: torch.nn.LSTM, params: FxpParams
) -> FixedPointLSTMWithHardActivations:
    lstm = FixedPointLSTMWithHardActivations(
        total_bits=params.total_bits,
        frac_bits=params.frac_bits,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        bias=reference.bias,
    ).double()
    weights = {"weight": reference.weight_ih_l0}
    recurrent_weights = {"weight": reference.weight_hh_l0}
    if reference.bias:
        weights["bias"] = reference.bias_ih_l0
        recurrent_weights["bias"] = reference.bias_hh_l0
    lstm.cell.linear_ih.load_state_dict(weights)
    lstm.cell.linear_hh.load_state_dict(recurrent_weights)
    return lstm


def lstm_bounds_in_lsb(
    reference: torch.nn.LSTM,
    steps: list[Step],
    x_quantized: torch.Tensor,
    state_error: float,
    params: FxpParams,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Worst case error of each hidden state and of each cell state.

    state_error is the largest error of the initial states. The errors are
    propagated through each time step:

    - The linear layers add the rounding errors of weights, inputs, bias and
      output, as well as the error of h from the previous step.
    - HardSigmoid has a slope of 0.25 and truncates its output (one LSB at most).
    - HardTanh passes on the error of its input at most.
    - Products use f_q * c_q - f * c = f_q * (c_q - c) + (f_q - f) * c.
    - Half an LSB is allowed for rounding of c and of h, so the bounds hold with
      and without quantized states.
    """
    lsb = params.minimum_step_as_rational
    constant_terms = int(reference.bias) + 1
    weight_ih = reference.weight_ih_l0.abs()
    weight_hh = reference.weight_hh_l0.abs()
    error_h = torch.full_like(steps[0].h_previous, state_error)
    error_c = torch.full_like(steps[0].c_previous, state_error)
    bounds_h, bounds_c = [], []

    for step, x_t in zip(steps, x_quantized.unbind(dim=1)):
        inputs = x_t.abs().sum(dim=-1, keepdim=True)
        error_ih = 0.5 * lsb * (inputs + weight_ih.sum(dim=-1) + constant_terms)
        states = (step.h_previous.abs() + error_h).sum(dim=-1, keepdim=True)
        error_hh = 0.5 * lsb * (states + constant_terms) + error_h @ weight_hh.T
        error_zi, error_zf, error_zg, error_zo = (error_ih + error_hh).chunk(4, dim=-1)

        error_i = (0.25 * error_zi + lsb).clamp(max=1.0)
        error_f = (0.25 * error_zf + lsb).clamp(max=1.0)
        error_o = (0.25 * error_zo + lsb).clamp(max=1.0)
        error_g = error_zg.clamp(max=2.0)

        error_c = (
            (step.f + error_f).clamp(max=1.0) * error_c
            + step.c_previous.abs() * error_f
            + (step.i + error_i).clamp(max=1.0) * error_g
            + step.g.abs() * error_i
            + 0.5 * lsb
        )
        error_h = (
            (step.o + error_o).clamp(max=1.0) * error_c.clamp(max=2.0)
            + hard_tanh(step.c).abs() * error_o
            + 0.5 * lsb
        )
        bounds_h.append(error_h / lsb)
        bounds_c.append(error_c / lsb)

    return torch.stack(bounds_h, dim=1), torch.stack(bounds_c, dim=1)


@pytest.mark.parametrize("bias", [True, False])
def test_float_reference_matches_torch_lstm(bias: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    reference = create_torch_lstm(bias, generator)
    x = random_tensor((8, SEQUENCE_LENGTH, INPUT_SIZE), 1.0, generator)
    h = random_tensor((8, HIDDEN_SIZE), 1.0, generator)
    c = random_tensor((8, HIDDEN_SIZE), 1.0, generator)

    with torch.no_grad():
        steps = run_float_lstm(reference, x, (h, c), torch.sigmoid, torch.tanh)
        outputs, (_, final_c) = reference(x, (h.unsqueeze(0), c.unsqueeze(0)))

    actual = torch.stack([step.h for step in steps], dim=1)
    torch.testing.assert_close(actual, outputs, rtol=0, atol=1e-12)
    torch.testing.assert_close(steps[-1].c, final_c.squeeze(0), rtol=0, atol=1e-12)


@pytest.mark.parametrize("total_bits, frac_bits", BIT_WIDTHS)
@pytest.mark.parametrize("bias", [True, False])
def test_lstm_single_step_quantization_error(
    total_bits: int, frac_bits: int, bias: bool, record_property: RecordProperty
) -> None:
    params = FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    operations = nn_fxp.MathOperations(FxpArithmetic(params))
    generator = torch.Generator().manual_seed(0)
    reference = create_torch_lstm(bias, generator)
    layer = create_fixed_point_lstm(reference, params)
    batch_size = 256
    x = random_tensor((batch_size, 1, INPUT_SIZE), 1.0, generator)
    h = random_tensor((batch_size, HIDDEN_SIZE), 1.0, generator)
    c = random_tensor((batch_size, HIDDEN_SIZE), 2.0, generator)

    with torch.no_grad():
        x_quantized = operations.quantize(x)
        state = (
            operations.quantize(h).unsqueeze(0),
            operations.quantize(c).unsqueeze(0),
        )
        outputs, (_, final_c) = layer(x_quantized, state)
        steps = run_float_lstm(reference, x, (h, c), hard_sigmoid, hard_tanh)
        bound_h, bound_c = lstm_bounds_in_lsb(
            reference,
            steps,
            x_quantized,
            state_error=0.5 * params.minimum_step_as_rational,
            params=params,
        )

    assert_no_saturation(steps[0].c, bound_c[:, 0], params)
    assert_within_bound(
        "hidden_state",
        error_in_lsb(outputs[:, 0], steps[0].h, params),
        bound_h[:, 0],
        record_property,
    )
    assert_within_bound(
        "cell_state",
        error_in_lsb(final_c.squeeze(0), steps[0].c, params),
        bound_c[:, 0],
        record_property,
    )


@pytest.mark.parametrize("total_bits, frac_bits", BIT_WIDTHS)
@pytest.mark.parametrize("bias", [True, False])
def test_lstm_sequence_quantization_error(
    total_bits: int, frac_bits: int, bias: bool, record_property: RecordProperty
) -> None:
    params = FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    operations = nn_fxp.MathOperations(FxpArithmetic(params))
    generator = torch.Generator().manual_seed(0)
    reference = create_torch_lstm(bias, generator)
    layer = create_fixed_point_lstm(reference, params)
    batch_size = 64
    x = random_tensor((batch_size, SEQUENCE_LENGTH, INPUT_SIZE), 1.0, generator)
    zeros = torch.zeros((batch_size, HIDDEN_SIZE), dtype=torch.float64)

    with torch.no_grad():
        x_quantized = operations.quantize(x)
        outputs, (_, final_c) = layer(x_quantized)
        steps = run_float_lstm(reference, x, (zeros, zeros), hard_sigmoid, hard_tanh)
        torch_outputs, _ = reference(x)
        bound_h, bound_c = lstm_bounds_in_lsb(
            reference, steps, x_quantized, state_error=0.0, params=params
        )

    expected = torch.stack([step.h for step in steps], dim=1)
    expected_c = torch.stack([step.c for step in steps], dim=1)
    error = error_in_lsb(outputs, expected, params)
    for time_step in range(SEQUENCE_LENGTH):
        ErrorStats.from_error(error[:, time_step]).report(
            f"hidden_state_step_{time_step}", record_property
        )
    ErrorStats.from_error(error_in_lsb(outputs, torch_outputs, params)).report(
        "total_against_torch_lstm", record_property
    )

    assert_no_saturation(expected_c, bound_c, params)
    assert_within_bound("hidden_state", error, bound_h, record_property)
    assert_within_bound(
        "final_cell_state",
        error_in_lsb(final_c.squeeze(0), expected_c[:, -1], params),
        bound_c[:, -1],
        record_property,
    )
