from itertools import batched

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from cocotb.types import LogicArray

import elasticai.creator_plugins.multipliers as multipliers
from elasticai.creator.arithmetic import int_converter
from elasticai.creator.testing import CocotbTestFixture, eai_testbench

from .mac_core_test import (
    build_testdata,
    build_testdata_max,
    build_testdata_min,
    model_mac,
)


@cocotb.test()
@eai_testbench
async def mac_core_seq_tb(
    dut,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
    data_in: list[list[int]],
    weights_in: list[list[int]],
    bias_in: list[int],
    **_,
):
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.DO_CLEAR.value = 0
    dut.DO_BIAS.value = 0
    dut.IN_BIAS.value = 0
    dut.IN_WEIGHTS.value = 0
    dut.IN_DATA.value = 0

    cocotb.start_soon(Clock(dut.CLK_SYS, 2, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.EN.value = 1
    await FallingEdge(dut.CLK_SYS)
    assert dut.RDY.value == 1
    conv = int_converter(total_bits=bitwidth, signed=is_signed)
    num_steps = (bitwidth + 1) // 2

    def pack(values: list[int]) -> LogicArray:
        return LogicArray(
            "".join(
                conv.integer_to_binary_string_verilog(v).split("b")[-1]
                for v in reversed(values)
            )
        )

    for data0, weights0, bias0 in zip(data_in, weights_in, bias_in):
        dut.IN_BIAS.value = bias0
        groups = zip(batched(weights0, num_mult), batched(data0, num_mult))
        for number, (weights, data) in enumerate(groups):
            dut.IN_WEIGHTS.value = pack(list(weights))
            dut.IN_DATA.value = pack(list(data))
            dut.DO_CALC.value = 1
            dut.DO_CLEAR.value = int(number == 0)
            await FallingEdge(dut.CLK_SYS)
            dut.DO_CALC.value = 0
            dut.DO_CLEAR.value = 0
            cycles = 0
            while dut.RDY.value != 1:
                await FallingEdge(dut.CLK_SYS)
                cycles += 1
            assert cycles == num_steps - 1

        while dut.OUT_VALID.value != 1:
            await FallingEdge(dut.CLK_SYS)
        check = model_mac(
            bias=bias0,
            weights=weights0,
            data=data0,
            bitwidth=bitwidth,
            is_signed=is_signed,
        )
        result = dut.OUT_DATA.value.to_signed()
        assert result == check, f"bias {bias0}, data {data0}, weights {weights0}"


def run_core(
    cocotb_test_fixture: CocotbTestFixture,
    testdata: tuple[list[list[int]], list[list[int]], list[int]],
    params: dict[str, int],
) -> None:
    data, weights, bias = testdata
    cocotb_test_fixture.write({"data_in": data, "weights_in": weights, "bias_in": bias})
    cocotb_test_fixture.set_top_module_name("MAC_CORE_SEQ")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package("mac", "verilog/mac_core_seq.v")
    cocotb_test_fixture.add_srcs_from_package(
        multipliers, "verilog/mult_booth_signed.v"
    )
    cocotb_test_fixture.run(params=params, defines={})


def core_params(bitwidth: int, num_params: int, num_mult: int) -> dict[str, int]:
    return {
        "BITWIDTH": bitwidth,
        "NUM_MULT": num_mult,
        "BITS_OVERSIZE": int(np.ceil(np.log2(num_params))),
        "BITS_SCALE_BIAS": 0,
        "BITS_SCALE_DOUT": 0,
    }


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with BITWIDTH 8, NUM_MULT 2 and one oversize bit."""
    bitwidth, num_params, num_mult, is_signed = 8, 4, 2, True
    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "num_params": num_params,
            "num_mult": num_mult,
            "is_signed": is_signed,
        }
    )
    testdata = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=16
    )
    run_core(cocotb_test_fixture, testdata, params={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params, num_mult", [(6, 12, 3)])
@pytest.mark.parametrize("is_signed", [True])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
) -> None:
    testdata = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=16
    )
    run_core(cocotb_test_fixture, testdata, core_params(bitwidth, num_params, num_mult))


@pytest.mark.simulation
@pytest.mark.parametrize("build_testdata_extreme", ["max", "min"])
@pytest.mark.parametrize("is_signed", [True])
def test_worst_case(
    cocotb_test_fixture: CocotbTestFixture, build_testdata_extreme: str, is_signed: bool
) -> None:
    """Largest and smallest values: the output saturates."""
    bitwidth, num_params, num_mult = 8, 16, 2
    build = (
        build_testdata_max if build_testdata_extreme == "max" else build_testdata_min
    )
    testdata = build(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=4
    )
    cocotb_test_fixture.write(
        {"bitwidth": bitwidth, "num_params": num_params, "num_mult": num_mult}
    )
    run_core(cocotb_test_fixture, testdata, core_params(bitwidth, num_params, num_mult))
