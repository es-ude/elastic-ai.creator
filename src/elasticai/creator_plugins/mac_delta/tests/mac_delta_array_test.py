from math import ceil

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotb.types import LogicArray
from cocotb.utils import get_sim_time

import elasticai.creator_plugins.mac_delta as mac_delta
import elasticai.creator_plugins.multipliers as multipliers
from elasticai.creator.arithmetic import int_converter
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins.mac_delta.tests.mac_delta_core_test import (
    model_mac,
    write_delta_testdata,
)


@cocotb.test()
@eai_testbench
async def mac_delta_tb(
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
    delta_mode: int = 0,
):
    period_clk = 2

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 1
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.IN_BIAS.value = 0
    dut.IN_WEIGHTS.value = 0
    dut.IN_DATA.value = 0
    dut.INITIAL_WEIGHT.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await Timer(4 * period_clk, unit="ns")
    for idx in range(4):
        await RisingEdge(dut.CLK_SYS)
        dut.RSTN.value = idx % 2
    await RisingEdge(dut.CLK_SYS)
    dut.RSTN.value = 1
    for _ in range(4):
        await RisingEdge(dut.CLK_SYS)

    # Apply data and test
    dut.EN.value = 1
    for _ in range(4):
        await RisingEdge(dut.CLK_SYS)

    conv_data = int_converter(total_bits=bitwidth, signed=is_signed)
    conv_wght = int_converter(total_bits=deltawidth, signed=is_signed)

    for data0, gain0, bias0, gain1, init1 in zip(
        data_in, weights_in, bias_in, weights_delta, weights_init
    ):
        await RisingEdge(dut.CLK_SYS)
        val_data = ""
        val_gain = ""
        for data, gain in zip(data0[::-1], gain1[::-1]):
            val_data += conv_data.integer_to_binary_string_verilog(data).split("b")[-1]
            val_gain += conv_wght.integer_to_binary_string_verilog(gain).split("b")[-1]

        dut.IN_BIAS.value = bias0
        dut.INITIAL_WEIGHT.value = init1
        dut.IN_WEIGHTS.value = LogicArray(val_gain)
        dut.IN_DATA.value = LogicArray(val_data)

        await RisingEdge(dut.CLK_SYS)
        dut.DO_CALC.value = 1
        t0 = get_sim_time("ns")
        await RisingEdge(dut.CLK_SYS)
        dut.DO_CALC.value = 0
        await RisingEdge(dut.CLK_SYS)

        await RisingEdge(dut.DATA_RDY)
        t1 = get_sim_time("ns")
        assert dut.DATA_RDY.value == 1
        await RisingEdge(dut.CLK_SYS)
        check = model_mac(
            bias=bias0,
            weights=gain0,
            data=data0,
            bitwidth=bitwidth,
            is_signed=is_signed,
        )
        result = dut.OUT_DATA.value.to_signed()

        dt = int((t1 - t0) / period_clk)
        assert dt == ceil(num_params / num_mult) + 3
        if check != result:
            print("\n")
            print(data0)
            print(bias0)
            print(gain0)
            print("\n")
            print(init1)
            print(gain1)
            print(check, dut.mac_out.value.to_signed(), dut.OUT_DATA.value.to_signed())
        assert dut.OUT_DATA.value.to_signed() == check


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture):
    bitwidth, deltawidth, num_params, num_mult = 8, 4, 2, 2
    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "deltawidth": deltawidth,
            "num_params": num_params,
            "num_mult": num_mult,
            "is_signed": True,
        }
    )
    write_delta_testdata(
        cocotb_test_fixture, bitwidth, deltawidth, num_params, delta_mode=0
    )

    cocotb_test_fixture.set_top_module_name("MAC_DELTA")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(mac_delta, "verilog/mac_delta_array.v")
    cocotb_test_fixture.add_srcs_from_package(mac_delta, "verilog/mac_delta_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, deltawidth, num_params, num_mult", [(8, 6, 10, 8)])
@pytest.mark.parametrize("delta_mode", [0, 1])
@pytest.mark.parametrize("is_signed", [True])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    deltawidth: int,
    num_params: int,
    num_mult: int,
    delta_mode: int,
    is_signed: bool,
):
    artifact_dir = cocotb_test_fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"

    mac_delta.load_and_plugin(
        type="mac_delta_array",
        id="",
        params={
            "INPUT_BITWIDTH": bitwidth,
            "INPUT_DELTAWIDTH": deltawidth,
            "INPUT_NUM_DATA": num_params,
            "NUM_MULT_PARALLEL": num_mult,
            "DELTA_MODE": delta_mode,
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
    write_delta_testdata(
        cocotb_test_fixture, bitwidth, deltawidth, num_params, delta_mode
    )

    cocotb_test_fixture.set_top_module_name("MAC_DELTA")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
