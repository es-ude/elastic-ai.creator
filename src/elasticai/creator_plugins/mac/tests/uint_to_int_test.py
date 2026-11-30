from random import randint

import cocotb
import pytest
from cocotb.triggers import Timer

from elasticai.creator.arithmetic import int_arithmetic
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins.mac import load_and_plugin


@cocotb.test()
@eai_testbench
async def int_transform_random_positive(dut, bitwidth: int):
    arith = int_arithmetic(total_bits=bitwidth, signed=True)
    for _ in range(2 ** (bitwidth - 2)):
        val = randint(0, arith.maximum_as_integer)
        dut.A.value = val
        await Timer(2, unit="step")
        assert dut.Q.value.to_signed() == val


@cocotb.test()
@eai_testbench
async def int_transform_random_negative(dut, bitwidth: int):
    arith = int_arithmetic(total_bits=bitwidth, signed=True)
    for _ in range(2 ** (bitwidth - 2)):
        val = randint(arith.minimum_as_integer, -1)
        dut.A.value = arith.to_twos(val)
        await Timer(2, unit="step")
        assert dut.Q.value.to_signed() == val


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture):
    cocotb_test_fixture.write({"bitwidth": 12})
    cocotb_test_fixture.set_top_module_name("UINT_TO_INT")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package("mac", "verilog/uint_to_int.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int):
    artifact_dir = cocotb_test_fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"

    load_and_plugin(
        type="uint_to_int",
        id=f"{bitwidth}",
        params={"BITWIDTH": bitwidth},
        packages=["mac"],
        path2save=build_dir,
    )

    cocotb_test_fixture.set_top_module_name("UINT_TO_INT")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
