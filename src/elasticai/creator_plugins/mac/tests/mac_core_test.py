from itertools import batched
from math import ceil
from random import randint

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge
from cocotb.types import LogicArray
from cocotb.utils import get_sim_time

import elasticai.creator_plugins.adders as adders
import elasticai.creator_plugins.multipliers as multipliers
from elasticai.creator.arithmetic import int_arithmetic, int_converter
from elasticai.creator.testing import CocotbTestFixture, eai_testbench


def build_testdata(
    bitwidth: int, num_params: int, is_signed: bool, repeats: int = 16
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    arith = int_arithmetic(total_bits=bitwidth, signed=is_signed)

    data = [
        [
            randint(arith.minimum_as_integer, arith.maximum_as_integer)
            for _ in range(num_params)
        ]
        for _ in range(repeats)
    ]
    weights = [
        [
            randint(arith.minimum_as_integer, arith.maximum_as_integer)
            for _ in range(num_params)
        ]
        for _ in range(repeats)
    ]
    bias = [
        randint(arith.minimum_as_integer, arith.maximum_as_integer)
        for _ in range(repeats)
    ]
    return data, weights, bias


def build_testdata_max(
    bitwidth: int, num_params: int, is_signed: bool, repeats: int = 16
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    arith = int_arithmetic(total_bits=bitwidth, signed=is_signed)

    data = [
        [arith.maximum_as_integer for _ in range(num_params)] for _ in range(repeats)
    ]
    weights = [
        [arith.maximum_as_integer for _ in range(num_params)] for _ in range(repeats)
    ]
    bias = [arith.maximum_as_integer for _ in range(repeats)]
    return data, weights, bias


def build_testdata_min(
    bitwidth: int, num_params: int, is_signed: bool, repeats: int = 16
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    arith = int_arithmetic(total_bits=bitwidth, signed=is_signed)

    data = [
        [arith.minimum_as_integer for _ in range(num_params)] for _ in range(repeats)
    ]
    weights = [
        [arith.maximum_as_integer for _ in range(num_params)] for _ in range(repeats)
    ]
    bias = [arith.minimum_as_integer for _ in range(repeats)]
    return data, weights, bias


def model_mac(
    bias: int,
    weights: list,
    data: list,
    bitwidth: int,
    is_signed: bool,
    bits_scale_dout: int = 0,
) -> int:
    """MAC_CORE rounds half up before cutting off bits_scale_dout bits"""
    arith = int_arithmetic(total_bits=bitwidth, signed=is_signed)
    round_half = (1 << bits_scale_dout) >> 1
    total = bias + int(np.sum(np.array(weights) * np.array(data))) + round_half
    return arith.clamp(total >> bits_scale_dout)


def get_latency(num_params: int, num_mult: int) -> int:
    """Clock cycles of one calculation: the steps with data and one for the last
    products, also used by the hardware test"""
    return ceil(num_params / num_mult) + 1


@cocotb.test()
@eai_testbench
async def mac_calculation(
    dut,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
    data_in: list[list[int]],
    weights_in: list[list[int]],
    bias_in: list[int],
):
    period_clk = 2

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 1
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.DO_CLEAR.value = 0
    dut.DO_BIAS.value = 0
    dut.IN_BIAS.value = 0
    dut.IN_WEIGHTS.value = 0
    dut.IN_DATA.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    for idx in range(8):
        dut.RSTN.value = idx % 2
        await ClockCycles(dut.CLK_SYS, 2)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)
    conv = int_converter(total_bits=bitwidth, signed=is_signed)

    for data0, gain0, bias0 in zip(data_in, weights_in, bias_in):
        t0 = get_sim_time("ns")
        dut.DO_CALC.value = 1
        dut.DO_CLEAR.value = 1
        dut.IN_BIAS.value = bias0
        weights_batched = [list(b) for b in batched(data0, num_mult)]
        data_batched = [list(b) for b in batched(gain0, num_mult)]
        for gain, data in zip(weights_batched, data_batched):
            dut.IN_DATA.value = LogicArray(
                "".join(
                    conv.integer_to_binary_string_verilog(d).split("b")[-1]
                    for d in data
                )
            )
            dut.IN_WEIGHTS.value = LogicArray(
                "".join(
                    conv.integer_to_binary_string_verilog(g).split("b")[-1]
                    for g in gain
                )
            )
            await RisingEdge(dut.CLK_SYS)
            dut.DO_CLEAR.value = 0

        dut.IN_WEIGHTS.value = 0
        dut.IN_DATA.value = 0
        await ClockCycles(dut.CLK_SYS, 1)
        dut.DO_CALC.value = 0
        await ReadOnly()
        t1 = get_sim_time("ns")
        result = dut.OUT_DATA.value.to_signed()
        await ClockCycles(dut.CLK_SYS, 4)
        # Checking results
        check = model_mac(
            bias=bias0,
            weights=gain0,
            data=data0,
            bitwidth=bitwidth,
            is_signed=is_signed,
        )
        dt = int((t1 - t0) / period_clk)
        assert dt == get_latency(num_params, num_mult)
        assert result == check, f"bias {bias0}, data {data0}, weights {gain0}"


def run_core(
    cocotb_test_fixture: CocotbTestFixture,
    testdata: tuple[list[list[int]], list[list[int]], list[int]],
    params: dict[str, int],
    multiplier: str = "mult_dsp_signed",
) -> None:
    data, weights, bias = testdata
    cocotb_test_fixture.write({"data_in": data, "weights_in": weights, "bias_in": bias})

    cocotb_test_fixture.set_top_module_name("MAC_CORE")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package("mac", "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, f"verilog/{multiplier}.v")
    if multiplier != "mult_dsp_signed":
        cocotb_test_fixture.add_srcs_from_package(adders, "verilog/adder_*.v")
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
@pytest.mark.parametrize("bitwidth", [4, 8])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [2])
@pytest.mark.parametrize("is_signed", [True])
def test_worst_case_overflow(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    testdata = build_testdata_max(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    run_core(cocotb_test_fixture, testdata, core_params(bitwidth, num_params, num_mult))


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [4, 8])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [2])
@pytest.mark.parametrize("is_signed", [True])
def test_worst_case_underflow(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    testdata = build_testdata_min(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    run_core(cocotb_test_fixture, testdata, core_params(bitwidth, num_params, num_mult))


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture):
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
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    run_core(cocotb_test_fixture, testdata, params={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params, num_mult", [(6, 32, 4)])
@pytest.mark.parametrize("is_signed", [True])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    testdata = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    run_core(cocotb_test_fixture, testdata, core_params(bitwidth, num_params, num_mult))


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6, 8])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [4])
@pytest.mark.parametrize("is_signed", [True])
def test_build_lut(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    testdata = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    run_core(
        cocotb_test_fixture,
        testdata,
        core_params(bitwidth, num_params, num_mult),
        multiplier="mult_lut_signed",
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6, 8])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [4])
@pytest.mark.parametrize("is_signed", [True])
def test_build_dadda(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    testdata = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    run_core(
        cocotb_test_fixture,
        testdata,
        core_params(bitwidth, num_params, num_mult),
        multiplier=f"mult_dadda_s{bitwidth}",
    )
