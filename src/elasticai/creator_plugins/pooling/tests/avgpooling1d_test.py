from fractions import Fraction
from math import floor
from random import Random

import cocotb
import pytest
import torch
from cocotb.triggers import Timer

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator.nn.fixed_point import AvgPooling1d
from elasticai.creator.nn.integer.avgpooling1d import AVGPooling1d
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins import pooling
from elasticai.creator_plugins.pooling.utils import load_and_plugin


def pack(values: list[int], bitwidth: int) -> int:
    """The first value is in the highest bits."""
    word = 0
    for value in values:
        word = (word << bitwidth) | (value & ((1 << bitwidth) - 1))
    return word


def unpack_signed(bus: int, num_values: int, bitwidth: int) -> list[int]:
    mask = (1 << bitwidth) - 1
    sign = 1 << (bitwidth - 1)
    values = [(bus >> (idx * bitwidth)) & mask for idx in reversed(range(num_values))]
    return [val - (1 << bitwidth) if val & sign else val for val in values]


def build_stimuli(
    bitwidth: int, num_inputs: int, num_channels: int, repeats: int = 200
) -> list[list[int]]:
    """Samples of the shape (channels, seq_len), flattened in row-major order."""
    config = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    lower, upper = config.minimum_as_integer, config.maximum_as_integer
    size = num_inputs * num_channels
    rand = Random(1)

    stimuli = [[val] * size for val in (lower, -1, 0, 1, upper)]
    # Small sums around zero check the rounding of both signs
    for total in range(-2 * num_inputs, 2 * num_inputs + 1):
        base, rest = divmod(total, num_inputs)
        channel = [base + 1] * rest + [base] * (num_inputs - rest)
        if all(lower <= val <= upper for val in channel):
            stimuli.append(channel * num_channels)
    stimuli.extend(
        [[rand.randint(lower, upper) for _ in range(size)] for _ in range(repeats)]
    )
    return stimuli


def model_exact(
    sample: list[int],
    bitwidth_out: int,
    num_inputs: int,
    num_channels: int,
    z_x: int,
    z_y: int,
    m_q: int,
    m_q_shift: int,
) -> list[int]:
    """Reference with exact rational arithmetic, rounding down."""
    result = []
    for channel in range(num_channels):
        values = sample[channel * num_inputs : (channel + 1) * num_inputs]
        total = sum(val - z_x for val in values)
        scaled = floor(Fraction(total * m_q, 2**m_q_shift))
        limit = 2 ** (bitwidth_out - 1)
        result.append(min(max(scaled + z_y, -limit), limit - 1))
    return result


def build_integer_layer(
    num_inputs: int, num_channels: int, quant_bits: int
) -> AVGPooling1d:
    return AVGPooling1d(
        name="avgpooling1d",
        in_features=num_inputs,
        out_features=1,
        in_num_dimensions=num_channels,
        out_num_dimensions=num_channels,
        quant_bits=quant_bits,
    )


def run_integer_layer(
    layer: AVGPooling1d, sample: list[int], num_inputs: int, num_channels: int
) -> list[int]:
    # The layer expects (batch, seq_len, channels)
    xin = torch.tensor(sample, dtype=torch.int32).view(num_channels, num_inputs)
    return layer.int_forward(xin.T.unsqueeze(0)).flatten().tolist()


@cocotb.test()
@eai_testbench
async def check_transfer_function(
    dut,
    width_in: int,
    width_out: int,
    stimuli: list,
    expected: list,
    **_,  # the fixture also passes the pytest parameters
):
    assert len(dut.A) == width_in * len(stimuli[0])
    assert len(dut.Q) == width_out * len(expected[0])

    for sample, check in zip(stimuli, expected, strict=True):
        dut.A.value = pack(sample, width_in)
        await Timer(2, unit="step")
        result = unpack_signed(dut.Q.value.to_unsigned(), len(check), width_out)
        assert result == check, f"input: {sample}"


def _write_testdata(
    fixture: CocotbTestFixture,
    width_in: int,
    width_out: int,
    stimuli: list[list[int]],
    expected: list[list[int]],
) -> None:
    fixture.write(
        {
            "width_in": width_in,
            "width_out": width_out,
            "stimuli": stimuli,
            "expected": expected,
        }
    )


def _run_template(fixture: CocotbTestFixture, params: dict[str, int]) -> None:
    fixture.set_top_module_name("AVGPOOLING1D")
    fixture.clear_srcs()
    fixture.add_srcs_from_package(pooling, "verilog/avgpooling1d.v")
    fixture.run(params=params, defines={})


def _run_generated(fixture: CocotbTestFixture, id: str) -> None:
    fixture.set_top_module_name(f"AVGPOOLING1D_{id}")
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir("verilog/*.v")
    # No parameters are passed: the generated module must have them built in
    fixture.run(params={}, defines={})


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture):
    bitwidth, num_inputs, num_channels = 8, 4, 1
    stimuli = build_stimuli(bitwidth, num_inputs, num_channels)
    expected = [
        model_exact(
            sample,
            bitwidth,
            num_inputs,
            num_channels,
            z_x=0,
            z_y=0,
            m_q=1,
            m_q_shift=2,
        )
        for sample in stimuli
    ]
    _write_testdata(cocotb_test_fixture, bitwidth, bitwidth, stimuli, expected)
    _run_template(cocotb_test_fixture, params={})


@pytest.mark.simulation
def test_worst_case(cocotb_test_fixture: CocotbTestFixture):
    """The narrow output saturates in both directions."""
    bitwidth_in, bitwidth_out, num_inputs, num_channels = 8, 4, 4, 2
    scaling = dict(z_x=0, z_y=0, m_q=1, m_q_shift=2)
    stimuli = build_stimuli(bitwidth_in, num_inputs, num_channels)
    expected = [
        model_exact(sample, bitwidth_out, num_inputs, num_channels, **scaling)
        for sample in stimuli
    ]
    _write_testdata(cocotb_test_fixture, bitwidth_in, bitwidth_out, stimuli, expected)
    _run_template(
        cocotb_test_fixture,
        params={
            "BITWIDTH_IN": bitwidth_in,
            "BITWIDTH_OUT": bitwidth_out,
            "NUM_INPUTS": num_inputs,
            "NUM_CHANNELS": num_channels,
        },
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_inputs", [(6, 5)])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, num_inputs: int):
    """Uses the scaling of a calibrated integer-only layer after `precompute`."""
    num_channels = 3
    layer = build_integer_layer(num_inputs, num_channels, bitwidth)
    generator = torch.Generator().manual_seed(0)
    calibration = torch.randn(16, num_inputs, num_channels, generator=generator)
    layer.train()
    layer(calibration + 0.7)  # offset to get non-zero zero points
    layer.eval()
    layer.precompute()

    scaling = dict(
        z_x=int(layer.inputs_QParams.zero_point.item()),
        z_y=int(layer.outputs_QParams.zero_point.item()),
        m_q=int(layer.scale_factor_m_q.item()),
        m_q_shift=int(layer.scale_factor_m_q_shift.item()),
    )
    stimuli = build_stimuli(bitwidth, num_inputs, num_channels)
    check = [
        model_exact(sample, bitwidth, num_inputs, num_channels, **scaling)
        for sample in stimuli
    ]
    # int_forward rounds to the nearest value: it is equal or one step above
    for sample, expected in zip(stimuli, check, strict=True):
        reference = run_integer_layer(layer, sample, num_inputs, num_channels)
        assert all(
            0 <= ref - val <= 1 for ref, val in zip(reference, expected, strict=True)
        ), f"input: {sample}"
    _write_testdata(cocotb_test_fixture, bitwidth, bitwidth, stimuli, check)
    id = f"{bitwidth:02d}_{num_inputs:02d}"
    load_and_plugin(
        type="avgpooling1d",
        id=id,
        params={
            "BITWIDTH_IN": bitwidth,
            "BITWIDTH_OUT": bitwidth,
            "NUM_INPUTS": num_inputs,
            "NUM_CHANNELS": num_channels,
            "Z_X": scaling["z_x"],
            "Z_Y": scaling["z_y"],
            "M_Q": scaling["m_q"],
            "M_Q_SHIFT": scaling["m_q_shift"],
        },
        packages=["pooling"],
        path2save=cocotb_test_fixture.get_artifact_dir() / "verilog",
    )
    _run_generated(cocotb_test_fixture, id=id)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "total_bits, frac_bits, num_inputs, num_channels, kernel_size, stride",
    [
        (6, 3, 8, 2, None, None),  # power of two: a shift is sufficient
        (
            8,
            5,
            5,
            3,
            None,
            None,
        ),  # other length: uses the multiplier and the zero points
        (6, 3, 8, 2, 4, None),  # windows of a power of two
        (6, 3, 8, 2, 4, 2),  # overlapping windows
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    total_bits: int,
    frac_bits: int,
    num_inputs: int,
    num_channels: int,
    kernel_size: int | None,
    stride: int | None,
):
    layer = AvgPooling1d(
        total_bits=total_bits,
        frac_bits=frac_bits,
        kernel_size=kernel_size,
        stride=stride,
    )
    step = 2.0**-frac_bits
    stimuli = build_stimuli(total_bits, num_inputs, num_channels)
    xin = torch.tensor(stimuli).view(-1, num_channels, num_inputs) * step
    expected = (layer(xin) / step).flatten(start_dim=1).int().tolist()
    _write_testdata(cocotb_test_fixture, total_bits, total_bits, stimuli, expected)

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design(name="1").save_to(build_dir, take_vhdl=False)
    assert sorted(file.name for file in build_dir.glob("*.v")) == ["avgpooling1d_1.v"]
    _run_generated(cocotb_test_fixture, id="1")
