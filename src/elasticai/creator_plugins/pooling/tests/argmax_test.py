from importlib.resources import files
from pathlib import Path
from random import Random

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from torch import argmax, tensor

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator.nn.fixed_point import ArgMax
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import pooling
from elasticai.creator_plugins.pooling.utils import load_and_plugin


def pack(values: list[int], bitwidth: int) -> int:
    """The first value is in the highest bits."""
    word = 0
    for value in values:
        word = (word << bitwidth) | (value & ((1 << bitwidth) - 1))
    return word


def model_argmax(sample: list[int]) -> int:
    # torch returns the first index if the maximum occurs several times
    return int(argmax(tensor(sample)).item())


def build_stimuli(bitwidth: int, num_inputs: int) -> list[list[int]]:
    config = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    lower, upper = config.minimum_as_integer, config.maximum_as_integer
    rand = Random(1)

    stimuli = [[val] * num_inputs for val in (lower, -1, 0, upper)]
    for pos in range(num_inputs):
        # A single maximum at every position
        single = [lower] * num_inputs
        single[pos] = upper
        stimuli.append(single)
        # Several equal maxima starting at every position
        stimuli.append([lower] * pos + [upper] * (num_inputs - pos))
        # Zero is larger than all negative values (checks signed comparison)
        negative = [-1] * num_inputs
        negative[pos] = 0
        stimuli.append(negative)
    stimuli.extend(
        [[rand.randint(lower, upper) for _ in range(num_inputs)] for _ in range(200)]
    )
    # A small value range produces many ties
    stimuli.extend(
        [[rand.randint(-1, 1) for _ in range(num_inputs)] for _ in range(100)]
    )
    return stimuli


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
    num_inputs = len(stimuli[0])
    assert len(dut.VEC_IN) == width_in * num_inputs
    assert len(dut.DATA_OUT) == width_out * len(expected[0])

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
    dut.VEC_IN.value = 0
    cocotb.start_soon(Clock(dut.CLK_SYS, 2, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)
    assert dut.DATA_VALID.value == 0, "no valid result before the first run"

    for sample, check in zip(stimuli, expected, strict=True):
        dut.VEC_IN.value = pack(sample, width_in)
        dut.DO_CALC.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        dut.DO_CALC.value = 0

        await FallingEdge(dut.CLK_SYS)
        num_clocks = 1
        while dut.DATA_VALID.value != 1 and num_clocks <= num_inputs + 8:
            await FallingEdge(dut.CLK_SYS)
            num_clocks += 1
        assert num_clocks == num_inputs, f"input: {sample}"
        # int() also works for a 1-bit output, which has no to_unsigned()
        assert [int(dut.DATA_OUT.value)] == check, f"input: {sample}"
        await ClockCycles(dut.CLK_SYS, 2)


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
    fixture.set_top_module_name("ARGMAX")
    fixture.clear_srcs()
    fixture.add_srcs_from_package(pooling, "verilog/argmax.v")
    add_vector_input_wrapper(
        fixture, "ARGMAX", files=[Path(str(files(pooling))) / "verilog/argmax.v"]
    )
    fixture.run(params={}, defines={})


def _run_generated(fixture: CocotbTestFixture, id: str) -> None:
    fixture.set_top_module_name(f"ARGMAX_{id}")
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir("verilog/*.v")
    add_vector_input_wrapper(fixture, f"ARGMAX_{id}")
    # No parameters are passed: the generated module must have them built in
    fixture.run(params={}, defines={})


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture):
    bitwidth_in, bitwidth_out, num_inputs = 8, 2, 4
    stimuli = build_stimuli(bitwidth_in, num_inputs)
    expected = [[model_argmax(sample)] for sample in stimuli]
    _write_testdata(cocotb_test_fixture, bitwidth_in, bitwidth_out, stimuli, expected)
    _run_template(cocotb_test_fixture)


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth_in, num_inputs, bitwidth_out", [(6, 10, 4)])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth_in: int,
    num_inputs: int,
    bitwidth_out: int,
):
    stimuli = build_stimuli(bitwidth_in, num_inputs)
    expected = [[model_argmax(sample)] for sample in stimuli]
    _write_testdata(cocotb_test_fixture, bitwidth_in, bitwidth_out, stimuli, expected)
    id = f"{bitwidth_in:02d}"
    load_and_plugin(
        type="argmax",
        id=id,
        params={
            "BITWIDTH": bitwidth_in,
            "BITWIDTH_OUT": bitwidth_out,
            "SIZE_INPUT": num_inputs,
        },
        packages=["pooling"],
        path2save=cocotb_test_fixture.get_artifact_dir() / "verilog",
    )
    _run_generated(cocotb_test_fixture, id=id)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "total_bits, frac_bits, num_inputs, index_bits", [(6, 3, 5, 3), (8, 5, 10, 4)]
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    total_bits: int,
    frac_bits: int,
    num_inputs: int,
    index_bits: int,
):
    layer = ArgMax(total_bits=total_bits)
    stimuli = build_stimuli(total_bits, num_inputs)
    xin = tensor(stimuli) * 2.0**-frac_bits
    expected = [[index] for index in layer(xin).tolist()]
    _write_testdata(cocotb_test_fixture, total_bits, index_bits, stimuli, expected)

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design(name="1").save_to(build_dir, take_vhdl=False)
    assert sorted(file.name for file in build_dir.glob("*.v")) == ["argmax_1.v"]
    _run_generated(cocotb_test_fixture, id="1")
