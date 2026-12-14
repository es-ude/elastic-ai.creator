import cocotb
import numpy as np
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from tests.system_tests.sequential.hardware_chain_test import (
    BITWIDTH,
    INPUT_SHAPE,
    NUM_SAMPLES,
    create_model,
    estimate_cycles,
    pack,
    wait_for_data_valid,
)


@cocotb.test()
@eai_testbench
async def hardware_top_tb(
    dut,
    data_in: list[list[int]],
    expected: list[int],
    max_cycles: int,
    **_: object,
):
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
    assert dut.MOD_RDY.value == 1, "the network is ready after the reset"

    for sample, index in zip(data_in, expected, strict=True):
        dut.VEC_IN.value = pack(sample, BITWIDTH)
        dut.DO_CALC.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        dut.DO_CALC.value = 0
        assert dut.MOD_RDY.value == 0, f"busy after the start, input: {sample}"

        await wait_for_data_valid(dut, 0, max_cycles)
        await wait_for_data_valid(dut, 1, max_cycles)
        assert dut.DATA_OUT.value.to_unsigned() == index, f"input: {sample}"
        assert dut.MOD_RDY.value == 1, f"ready with the result, input: {sample}"

        for _cycle in range(max_cycles):
            await FallingEdge(dut.CLK_SYS)
            assert dut.DATA_VALID.value == 1, f"result stays valid, input: {sample}"
        assert dut.DATA_OUT.value.to_unsigned() == index, f"input: {sample}"

    dut.NEXT_RDY.value = 0
    await FallingEdge(dut.CLK_SYS)
    assert dut.MOD_RDY.value == 0, "not ready while the receiver is not ready"
    dut.DO_CALC.value = 1
    await ClockCycles(dut.CLK_SYS, max_cycles)
    assert dut.DATA_VALID.value == 1, "no new run while NEXT_RDY is low"
    assert dut.DATA_OUT.value.to_unsigned() == expected[-1]


@pytest.mark.simulation
@pytest.mark.parametrize("activation, frac_bits", [("prelu", 5)])
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    activation: str,
    frac_bits: int,
) -> None:
    """The top module which the Sequential writes, without own wiring."""
    fxp = FxpArithmetic(
        FxpParams(total_bits=BITWIDTH, frac_bits=frac_bits, signed=True)
    )
    rng = np.random.default_rng(frac_bits)
    model = create_model(activation, fxp, rng)

    data_in = rng.integers(
        fxp.minimum_as_integer,
        fxp.maximum_as_integer + 1,
        size=(NUM_SAMPLES, int(np.prod(INPUT_SHAPE))),
    ).tolist()
    model.eval()
    inputs = fxp.as_rational(
        torch.tensor(data_in, dtype=torch.float32).view(-1, *INPUT_SHAPE)
    )
    with torch.no_grad():
        expected = model(inputs).tolist()
    assert len(set(expected)) > 1

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    model.create_design("my_network").save_to(build_dir, take_vhdl=False)  # type: ignore

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "expected": expected,
            "max_cycles": 2 * estimate_cycles(model),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/**/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "MY_NETWORK")
    cocotb_test_fixture.run(params={}, defines={})
