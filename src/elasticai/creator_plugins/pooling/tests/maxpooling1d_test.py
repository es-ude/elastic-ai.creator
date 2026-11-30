from random import Random

import cocotb
import pytest
from cocotb.triggers import Timer
from torch import int32, tensor

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator.nn.fixed_point import MaxPooling1d as FxpMaxPooling1d
from elasticai.creator.nn.integer.maxpooling import MaxPooling1d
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
    bitwidth: int, num_inputs: int, num_channels: int, repeats: int = 100
) -> list[list[int]]:
    config = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    lower, upper = config.minimum_as_integer, config.maximum_as_integer
    size = num_inputs * num_channels
    rand = Random(1)

    stimuli = [[lower] * size, [upper] * size, [-1] * size, [0] * size]
    # A single maximum which walks through every position
    for pos in range(size):
        sample = [lower] * size
        sample[pos] = upper
        stimuli.append(sample)
    stimuli.extend(
        [[rand.randint(lower, upper) for _ in range(size)] for _ in range(repeats)]
    )
    return stimuli


def model_maxpooling1d(
    sample: list[int],
    bitwidth_in: int,
    bitwidth_out: int,
    num_inputs: int,
    num_channels: int,
    kernel_size: int,
) -> list[int]:
    """Integer-only layer as reference model."""
    layer = MaxPooling1d(
        name="maxpooling1d",
        in_features=num_inputs,
        out_features=num_inputs // kernel_size,
        in_num_dimensions=num_channels,
        out_num_dimensions=num_channels,
        kernel_size=kernel_size,
        quant_bits=bitwidth_in,
    )
    layer.eval()
    xin = tensor(sample, dtype=int32).view(1, num_channels, num_inputs)
    xout = layer.int_forward(xin).flatten().tolist()
    return [val >> (bitwidth_in - bitwidth_out) for val in xout]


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


def _run_template(fixture: CocotbTestFixture) -> None:
    fixture.set_top_module_name("MAXPOOLING1D")
    fixture.clear_srcs()
    fixture.add_srcs_from_package(pooling, "verilog/maxpooling1d.v")
    fixture.run(params={}, defines={})


def _run_generated(fixture: CocotbTestFixture, id: str) -> None:
    fixture.set_top_module_name(f"MAXPOOLING1D_{id}")
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir("verilog/*.v")
    # No parameters are passed: the generated module must have them built in
    fixture.run(params={}, defines={})


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture):
    bitwidth, num_inputs, num_channels, kernel_size = 8, 4, 1, 2
    stimuli = build_stimuli(bitwidth, num_inputs, num_channels)
    expected = [
        model_maxpooling1d(
            sample, bitwidth, bitwidth, num_inputs, num_channels, kernel_size
        )
        for sample in stimuli
    ]
    _write_testdata(cocotb_test_fixture, bitwidth, bitwidth, stimuli, expected)
    _run_template(cocotb_test_fixture)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth_in, bitwidth_out, num_inputs, num_channels, kernel_size",
    [(10, 8, 7, 3, 3)],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth_in: int,
    bitwidth_out: int,
    num_inputs: int,
    num_channels: int,
    kernel_size: int,
):
    stimuli = build_stimuli(bitwidth_in, num_inputs, num_channels)
    expected = [
        model_maxpooling1d(
            sample,
            bitwidth_in,
            bitwidth_out,
            num_inputs,
            num_channels,
            kernel_size,
        )
        for sample in stimuli
    ]
    _write_testdata(cocotb_test_fixture, bitwidth_in, bitwidth_out, stimuli, expected)
    id = f"{bitwidth_in:02d}"
    load_and_plugin(
        type="maxpooling1d",
        id=id,
        params={
            "BITWIDTH_IN": bitwidth_in,
            "BITWIDTH_OUT": bitwidth_out,
            "NUM_INPUTS": num_inputs,
            "NUM_CHANNELS": num_channels,
            "KERNEL_SIZE": kernel_size,
        },
        packages=["pooling"],
        path2save=cocotb_test_fixture.get_artifact_dir() / "verilog",
    )
    _run_generated(cocotb_test_fixture, id=id)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "total_bits, frac_bits, num_inputs, num_channels, kernel_size",
    [(6, 3, 8, 2, 2), (8, 5, 11, 3, 3)],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    total_bits: int,
    frac_bits: int,
    num_inputs: int,
    num_channels: int,
    kernel_size: int,
):
    layer = FxpMaxPooling1d(
        total_bits=total_bits,
        in_features=num_inputs,
        kernel_size=kernel_size,
        num_channels=num_channels,
    )
    step = 2.0**-frac_bits
    stimuli = build_stimuli(total_bits, num_inputs, num_channels)
    xin = tensor(stimuli).view(-1, num_channels, num_inputs) * step
    expected = (layer(xin) / step).flatten(start_dim=1).int().tolist()
    _write_testdata(cocotb_test_fixture, total_bits, total_bits, stimuli, expected)

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design(name="1").save_to(build_dir, take_vhdl=False)
    assert sorted(file.name for file in build_dir.glob("*.v")) == ["maxpooling1d_1.v"]
    _run_generated(cocotb_test_fixture, id="1")
