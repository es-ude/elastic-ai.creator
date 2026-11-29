from math import ceil

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

import elasticai.creator_plugins.multipliers as multipliers
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins.mac import load_and_plugin

from .mac_core_test import build_testdata, model_mac

ADR_START = 3


def pack(values: list[int], bitwidth: int) -> int:
    mask = (1 << bitwidth) - 1
    return sum((value & mask) << (i * bitwidth) for i, value in enumerate(values))


def build_memory(weights: list[int], bitwidth: int, num_mult: int) -> list[int]:
    words = [0] * ADR_START
    words += [
        pack(weights[i : i + num_mult], bitwidth)
        for i in range(0, len(weights), num_mult)
    ]
    return words


def address_bitwidth(num_params: int, num_mult: int) -> int:
    depth = ADR_START + ceil(num_params / num_mult)
    return (depth - 1).bit_length()


async def bram_model(dut, memory: list[int]) -> None:
    """BRAM with one cycle read latency."""
    while True:
        await FallingEdge(dut.CLK_SYS)
        address = dut.BRAM_ADR.value.to_unsigned()
        await RisingEdge(dut.CLK_SYS)
        dut.BRAM_DATA.value = memory[address]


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
    dut.ADR_START.value = ADR_START
    dut.IN_BIAS.value = 0
    dut.IN_DATA.value = 0
    dut.BRAM_DATA.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 2)
    for idx in range(8):
        dut.RSTN.value = idx % 2
        await ClockCycles(dut.CLK_SYS, 2)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    assert dut.DATA_RDY.value == 0

    memory = [0] * (ADR_START + ceil(num_params / num_mult))
    cocotb.start_soon(bram_model(dut, memory))

    # Apply data and test
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    assert dut.DATA_RDY.value == 1

    for data0, gain0, bias0 in zip(data_in, weights_in, bias_in):
        memory[:] = build_memory(gain0, bitwidth, num_mult)
        dut.IN_BIAS.value = bias0
        dut.IN_DATA.value = pack(data0, bitwidth)
        await ClockCycles(dut.CLK_SYS, 2)

        dut.DO_CALC.value = 1
        await RisingEdge(dut.CLK_SYS)
        dut.DO_CALC.value = 0

        num_clocks = 0
        await FallingEdge(dut.CLK_SYS)
        while dut.DATA_RDY.value != 1:
            await FallingEdge(dut.CLK_SYS)
            num_clocks += 1
        assert num_clocks == ceil(num_params / num_mult) + 1

        await ClockCycles(dut.CLK_SYS, 2)
        check = model_mac(
            bias=bias0,
            weights=gain0,
            data=data0,
            bitwidth=bitwidth,
            is_signed=is_signed,
        )
        result = dut.OUT_DATA.value.to_signed()
        if check != result:
            print("\n")
            print(f"bias: {bias0}")
            print(f"data: {data0}")
            print(f"weights: {gain0}")
            print(f"memory: {memory}")
        assert result == check


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("num_params", [6, 16])
@pytest.mark.parametrize("num_mult", [1, 2, 4])
@pytest.mark.parametrize("is_signed", [True])
def test_template_dsp(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    data0, weights0, bias0 = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    cocotb_test_fixture.write(
        {"data_in": data0, "weights_in": weights0, "bias_in": bias0}
    )

    cocotb_test_fixture.set_top_module_name("MAC_BRAM")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package("mac", "verilog/mac_bram.v")
    cocotb_test_fixture.add_srcs_from_package("mac", "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.run(
        params={
            "BITWIDTH": bitwidth,
            "SIZE_INPUT": num_params,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "INDEX_BITWIDTH": address_bitwidth(num_params, num_mult),
        },
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [1])
@pytest.mark.parametrize("is_signed", [True])
def test_build_dsp(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    artifact_dir = cocotb_test_fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"

    load_and_plugin(
        type="mac_bram",
        id="",
        params={
            "BITWIDTH": bitwidth,
            "SIZE_INPUT": num_params,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "INDEX_BITWIDTH": address_bitwidth(num_params, num_mult),
        },
        packages=["mac"],
        path2save=build_dir,
    )
    load_and_plugin(
        type="mult_dsp_signed",
        id="",
        params={"BITWIDTH": bitwidth},
        packages=["multipliers"],
        path2save=build_dir,
    )

    data0, weights0, bias0 = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    cocotb_test_fixture.write(
        {"data_in": data0, "weights_in": weights0, "bias_in": bias0}
    )
    cocotb_test_fixture.set_top_module_name("MAC_BRAM")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [1])
@pytest.mark.parametrize("is_signed", [True])
def test_build_lut(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    artifact_dir = cocotb_test_fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"

    load_and_plugin(
        type="mac_bram",
        id="",
        params={
            "BITWIDTH": bitwidth,
            "SIZE_INPUT": num_params,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "INDEX_BITWIDTH": address_bitwidth(num_params, num_mult),
        },
        packages=["mac"],
        path2save=build_dir,
    )
    load_and_plugin(
        type="mult_lut_signed",
        id="",
        params={"BITWIDTH": bitwidth},
        packages=["multipliers", "adders"],
        path2save=build_dir,
    )

    data0, weights0, bias0 = build_testdata(
        bitwidth=bitwidth, num_params=num_params, is_signed=is_signed, repeats=32
    )
    cocotb_test_fixture.write(
        {"data_in": data0, "weights_in": weights0, "bias_in": bias0}
    )
    cocotb_test_fixture.set_top_module_name("MAC_BRAM")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
