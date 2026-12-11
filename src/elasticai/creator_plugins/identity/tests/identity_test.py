from random import Random

import cocotb
import pytest
import torch
from cocotb.triggers import Timer

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator.nn import BufferedIdentity, BufferlessIdentity
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins import identity
from elasticai.creator_plugins.identity.utils import load_and_plugin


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


def build_stimuli(bitwidth: int, size: int) -> list[list[int]]:
    config = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    lower, upper = config.minimum_as_integer, config.maximum_as_integer
    rand = Random(1)

    stimuli = [[lower] * size, [upper] * size, [0] * size]
    stimuli.extend(
        [[rand.randint(lower, upper) for _ in range(size)] for _ in range(100)]
    )
    return stimuli


@cocotb.test()
@eai_testbench
async def check_transfer_function(
    dut,
    bitwidth: int,
    stimuli: list,
    expected: list,
    **_,  # the fixture also passes the pytest parameters
):
    assert len(dut.A) == bitwidth * len(stimuli[0])
    assert len(dut.Q) == bitwidth * len(expected[0])

    for sample, check in zip(stimuli, expected, strict=True):
        dut.A.value = pack(sample, bitwidth)
        await Timer(2, unit="step")
        result = unpack_signed(dut.Q.value.to_unsigned(), len(check), bitwidth)
        assert result == check, f"input: {sample}"


def _write_testdata(
    fixture: CocotbTestFixture,
    bitwidth: int,
    stimuli: list[list[int]],
    expected: list[list[int]],
) -> None:
    fixture.write({"bitwidth": bitwidth, "stimuli": stimuli, "expected": expected})


def _run_generated(fixture: CocotbTestFixture, id: str) -> None:
    fixture.set_top_module_name(f"IDENTITY_{id}")
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir("verilog/*.v")
    # No parameters are passed: the generated module must have them built in
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_inputs", [(8, 1)])
def test_template(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, num_inputs: int
):
    stimuli = build_stimuli(bitwidth, num_inputs)
    _write_testdata(cocotb_test_fixture, bitwidth, stimuli, stimuli)
    cocotb_test_fixture.set_top_module_name("IDENTITY")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(identity, "verilog/identity.v")
    cocotb_test_fixture.run(
        params={
            "BITWIDTH_IN": bitwidth,
            "BITWIDTH_OUT": bitwidth,
            "NUM_INPUTS": num_inputs,
        },
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_inputs", [(8, 6)])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, num_inputs: int):
    stimuli = build_stimuli(bitwidth, num_inputs)
    _write_testdata(cocotb_test_fixture, bitwidth, stimuli, stimuli)
    id = f"{bitwidth:02d}"
    load_and_plugin(
        type="identity",
        id=id,
        params={
            "BITWIDTH_IN": bitwidth,
            "BITWIDTH_OUT": bitwidth,
            "NUM_INPUTS": num_inputs,
        },
        packages=["identity"],
        path2save=cocotb_test_fixture.get_artifact_dir() / "verilog",
    )
    _run_generated(cocotb_test_fixture, id=id)


@pytest.mark.simulation
@pytest.mark.parametrize("total_bits, frac_bits, num_inputs", [(6, 3, 4)])
def test_codesign_buffered(
    cocotb_test_fixture: CocotbTestFixture,
    total_bits: int,
    frac_bits: int,
    num_inputs: int,
):
    layer = BufferedIdentity(total_bits=total_bits)
    step = 2.0**-frac_bits
    stimuli = build_stimuli(total_bits, num_inputs)
    xin = torch.tensor(stimuli) * step
    expected = (layer(xin) / step).int().tolist()
    _write_testdata(cocotb_test_fixture, total_bits, stimuli, expected)

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design(name="1").save_to(build_dir, take_vhdl=False)
    assert sorted(file.name for file in build_dir.glob("*.v")) == ["identity_1.v"]
    _run_generated(cocotb_test_fixture, id="1")


@pytest.mark.simulation
@pytest.mark.parametrize("total_bits, frac_bits, num_inputs", [(6, 3, 5)])
def test_codesign_bufferless(
    cocotb_test_fixture: CocotbTestFixture,
    total_bits: int,
    frac_bits: int,
    num_inputs: int,
):
    layer = BufferlessIdentity(total_bits=total_bits)
    step = 2.0**-frac_bits
    stimuli = build_stimuli(total_bits, num_inputs)
    xin = torch.tensor(stimuli) * step
    expected = (layer(xin) / step).int().tolist()
    _write_testdata(cocotb_test_fixture, total_bits, stimuli, expected)

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design(name="1").save_to(build_dir, take_vhdl=False)
    assert sorted(file.name for file in build_dir.glob("*.v")) == ["identity_1.v"]
    _run_generated(cocotb_test_fixture, id="1")
