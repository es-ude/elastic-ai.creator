from math import ceil, log2

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge
from cocotb.types import LogicArray
from cocotb.utils import get_sim_time

import elasticai.creator_plugins.mac_delta as mac_delta
import elasticai.creator_plugins.multipliers as multipliers
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins.mac_delta.tests.mac_delta_core_test import (
    build_testdata,
    get_full_weights_consecutive,
    get_full_weights_reference,
    model_mac,
)


def pack_words(values: list[int], bitwidth: int) -> str:
    """Concatenates signed values to a binary string, the first value at the LSB."""
    mask = (1 << bitwidth) - 1
    return "".join(f"{value & mask:0{bitwidth}b}" for value in reversed(values))


async def bram_model(
    dut, weight_memory: list[int], data_memory: list[int], num_mult: int
) -> None:
    """Memory for weights and data with one cycle read latency."""
    ramwidth = dut.INPUT_RAMWIDTH.value.to_unsigned()
    bitwidth = dut.INPUT_BITWIDTH.value.to_unsigned()
    index_width = dut.INDEX_BITWIDTH.value.to_unsigned()
    while True:
        await FallingEdge(dut.CLK_SYS)
        packed_address = dut.IDX_BRAM.value.to_unsigned()
        addresses = [
            (packed_address >> (lane * index_width)) & ((1 << index_width) - 1)
            for lane in range(num_mult)
        ]
        await RisingEdge(dut.CLK_SYS)
        dut.IN_BRAM.value = LogicArray(
            pack_words([weight_memory[a] for a in addresses], ramwidth)
        )
        dut.IN_DATA.value = LogicArray(
            pack_words(
                [data_memory[a] if a < len(data_memory) else 0 for a in addresses],
                bitwidth,
            )
        )


@cocotb.test()
@eai_testbench
async def mac_calculation(
    dut,
    bitwidth: int,
    deltawidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
    data_in: list[list[int]],
    weights_in: list[list[int]],
    weights_delta: list[list[int]],
    weights_init: list[int],
    bias_in: list[int],
    delta_mode: int = 1,
):
    period_clk = 2

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 1
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.IN_BRAM.value = 0
    dut.IN_DATA.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 2)
    for idx in range(4):
        dut.RSTN.value = idx % 2
        await ClockCycles(dut.CLK_SYS, 2)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)

    # Apply data and test
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)

    for data0, gain0, bias0, gaind, gaini in zip(
        data_in, weights_in, bias_in, weights_delta, weights_init
    ):
        # Ordering in memory: delta weights, initial weight, bias
        memory = cocotb.start_soon(
            bram_model(dut, [*gaind, gaini, bias0], data0, num_mult)
        )
        await ClockCycles(dut.CLK_SYS, 2)

        t0 = get_sim_time("ns")
        dut.DO_CALC.value = 1
        await RisingEdge(dut.CLK_SYS)
        dut.DO_CALC.value = 0

        await RisingEdge(dut.DATA_RDY)
        t1 = get_sim_time("ns")
        await ClockCycles(dut.CLK_SYS, 2)
        memory.cancel()

        assert int((t1 - t0) / period_clk) == num_params // num_mult + 5
        check = model_mac(
            bias=bias0,
            weights=gain0,
            data=data0,
            bitwidth=bitwidth,
            is_signed=is_signed,
        )
        assert dut.OUT_DATA.value.to_signed() == check


def index_bitwidth(num_params: int) -> int:
    """Memory holds all delta weights, the initial weight and the bias."""
    return int(ceil(log2(num_params + 2)))


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, deltawidth", [(8, 4)])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [1, 4])
@pytest.mark.parametrize("delta_mode", [0, 1])
@pytest.mark.parametrize("is_signed", [True])
def test_mac_delta_bram_dsp(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    deltawidth: int,
    num_params: int,
    num_mult: int,
    delta_mode: int,
    is_signed: bool,
):
    data0, weightsd, weights0, bias0 = build_testdata(
        bitwidth_data=bitwidth,
        bitwidth_wght=deltawidth,
        num_params=num_params,
        is_signed=is_signed,
        repeats=32,
    )
    if delta_mode == 0:
        weights_full = get_full_weights_consecutive(
            weightsd=weightsd, weights0=weights0, bitwidth=bitwidth
        )
    else:
        weights_full = get_full_weights_reference(weightsd=weightsd, weights0=weights0)

    cocotb_test_fixture.write(
        {
            "data_in": data0,
            "weights_in": weights_full,
            "bias_in": bias0,
            "weights_delta": weightsd,
            "weights_init": weights0,
        }
    )

    cocotb_test_fixture.set_top_module_name("MAC_DELTA")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(mac_delta, "verilog/mac_delta_bram.v")
    cocotb_test_fixture.add_srcs_from_package(mac_delta, "verilog/mac_delta_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.run(
        params={
            "INPUT_BITWIDTH": bitwidth,
            "INPUT_RAMWIDTH": bitwidth,
            "INPUT_DELTAWIDTH": deltawidth,
            "INPUT_NUM_DATA": num_params,
            "NUM_MULT_PARALLEL": num_mult,
            "INDEX_BITWIDTH": index_bitwidth(num_params),
            "INDEX_WEIGHTS_START": 0,
            "DELTA_MODE": delta_mode,
        },
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, deltawidth", [(12, 4)])
@pytest.mark.parametrize("num_params", [32])
@pytest.mark.parametrize("num_mult", [1])
@pytest.mark.parametrize("is_signed", [True])
def test_mac_delta_bram_reference_dsp_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    deltawidth: int,
    num_params: int,
    num_mult: int,
    is_signed: bool,
):
    artifact_dir = cocotb_test_fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"

    mac_delta.load_and_plugin(
        type="mac_delta_bram",
        id="",
        params={
            "INPUT_BITWIDTH": bitwidth,
            "INPUT_RAMWIDTH": bitwidth,
            "INPUT_DELTAWIDTH": deltawidth,
            "INPUT_NUM_DATA": num_params,
            "NUM_MULT_PARALLEL": num_mult,
            "DELTA_MODE": 1,
            "INDEX_BITWIDTH": index_bitwidth(num_params),
            "INDEX_WEIGHTS_START": 0,
        },
        packages=["mac_delta"],
        path2save=build_dir,
    )
    mac_delta.load_and_plugin(
        type="mult_dsp_signed",
        id="",
        params={"BITWIDTH": bitwidth},
        packages=["multipliers"],
        path2save=build_dir,
    )

    data0, weightsd, weights0, bias0 = build_testdata(
        bitwidth_data=bitwidth,
        bitwidth_wght=deltawidth,
        num_params=num_params,
        is_signed=is_signed,
        repeats=32,
    )
    weights_full = get_full_weights_reference(weightsd=weightsd, weights0=weights0)

    cocotb_test_fixture.write(
        {
            "data_in": data0,
            "weights_in": weights_full,
            "bias_in": bias0,
            "weights_delta": weightsd,
            "weights_init": weights0,
        }
    )
    cocotb_test_fixture.set_top_module_name("MAC_DELTA")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
