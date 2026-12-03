import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from elasticai.creator.arithmetic import int_arithmetic
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins import multipliers
from elasticai.creator_plugins.multipliers.utils import (
    generate_mult_testdata,
    load_and_plugin,
)


@cocotb.test()
@eai_testbench
async def mult_calculation(dut, bitwidth: int, is_signed: bool):
    period_clk = 2
    dut.CLK.value = 0
    dut.RSTN.value = 1
    dut.START_FLAG.value = 0
    dut.A.value = 0
    dut.B.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK, period_clk, unit="ns").start())
    await Timer(4 * period_clk, unit="ns")
    for idx in range(4):
        await RisingEdge(dut.CLK)
        dut.RSTN.value = idx % 2

    await RisingEdge(dut.CLK)
    dut.RSTN.value = 1
    await Timer(4 * period_clk, unit="ns")
    assert dut.DRDY.value == 0

    # Apply tests
    arith = int_arithmetic(total_bits=bitwidth, signed=is_signed)
    input_a = generate_mult_testdata(arith)
    input_b = generate_mult_testdata(arith)

    arith_mult = int_arithmetic(total_bits=2 * bitwidth, signed=is_signed)
    num_steps = (bitwidth + 1) // 2 if is_signed else (bitwidth + 2) // 2
    for a, b in zip(input_a, input_b):
        await FallingEdge(dut.CLK)
        dut.A.value = arith.to_twos(a)
        dut.B.value = arith.to_twos(b)

        dut.START_FLAG.value = 1
        await FallingEdge(dut.CLK)
        dut.START_FLAG.value = 0

        for _ in range(num_steps - 1):
            assert dut.DRDY.value == 0
            await FallingEdge(dut.CLK)
        assert dut.DRDY.value == 1

        check = arith_mult.clamp(a * b)
        if is_signed:
            assert dut.Q.value.to_signed() == check
        else:
            assert dut.Q.value.to_unsigned() == check


@pytest.mark.simulation
@pytest.mark.parametrize("is_signed", [True, False])
def test_template(cocotb_test_fixture: CocotbTestFixture, is_signed: bool):
    sign = "signed" if is_signed else "unsigned"

    cocotb_test_fixture.write({"bitwidth": 16})
    cocotb_test_fixture.set_top_module_name(f"MULT_{sign.upper()}")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(
        multipliers, f"verilog/mult_booth_{sign}.v"
    )
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("is_signed", [True, False])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool):
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    sign = "signed" if is_signed else "unsigned"

    load_and_plugin(
        type=f"mult_booth_{sign}",
        id=f"{bitwidth}",
        params={"BITWIDTH": bitwidth},
        packages=["multipliers"],
        path2save=build_dir,
    )

    cocotb_test_fixture.set_top_module_name(f"MULT_{sign.upper()}")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
