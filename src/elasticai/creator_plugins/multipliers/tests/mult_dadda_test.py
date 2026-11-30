import cocotb
import pytest
from cocotb.triggers import Timer

from elasticai.creator.arithmetic import int_arithmetic
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins import adders, multipliers
from elasticai.creator_plugins.multipliers.utils import (
    generate_mult_testdata,
    load_and_plugin,
)


@cocotb.test()
@eai_testbench
async def mult_truthtable(dut, bitwidth: int, is_signed: bool):
    arith = int_arithmetic(total_bits=bitwidth, signed=is_signed)
    input_a = generate_mult_testdata(arith)
    input_a.extend([arith.minimum_as_integer, arith.maximum_as_integer])
    input_b = generate_mult_testdata(arith)
    input_b.extend([arith.maximum_as_integer, arith.minimum_as_integer])

    arith_mult = int_arithmetic(total_bits=2 * bitwidth, signed=is_signed)
    for a, b in zip(input_a, input_b):
        dut.A.value = a
        dut.B.value = b
        await Timer(2, unit="step")
        if is_signed:
            assert dut.Q.value.to_signed() == arith_mult.clamp(a * b)
        else:
            assert dut.Q.value.to_unsigned() == arith_mult.clamp(a * b)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed",
    [
        (2, True),
        (4, True),
        (6, True),
        (8, True),
        (10, True),
        (12, True),
        (6, False),
    ],
)
def test_template(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool
):
    sign = "signed" if is_signed else "unsigned"

    cocotb_test_fixture.set_top_module_name(f"MULT_{sign.upper()}")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(
        multipliers, f"verilog/mult_dadda_{sign[0]}{bitwidth}.v"
    )
    cocotb_test_fixture.add_srcs_from_package(adders, "verilog/adder_*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6])
@pytest.mark.parametrize("is_signed", [True, False])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool):
    """Dadda has no own generator, the LUT generators select the Dadda files."""
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    sign = "signed" if is_signed else "unsigned"

    load_and_plugin(
        type=f"mult_lut_{sign}",
        id=f"{bitwidth}",
        params={"BITWIDTH": bitwidth},
        packages=["multipliers", "adders"],
        path2save=build_dir,
    )

    cocotb_test_fixture.set_top_module_name(f"MULT_{sign.upper()}")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
