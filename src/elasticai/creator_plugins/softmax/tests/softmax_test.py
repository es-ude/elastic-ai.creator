from importlib.resources import files
from pathlib import Path

import cocotb
import numpy as np
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge
from cocotb.types import LogicArray
from cocotb.utils import get_sim_time

from elasticai.creator.nn.fixed_point import Softmax
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import multipliers, softmax
from elasticai.creator_plugins.softmax.src.softmax import (
    computation_cycles,
    recip_table,
)
from elasticai.creator_plugins.softmax.utils import load_and_plugin

PERIOD_NS = 2


def pack(values: list[int], bitwidth: int) -> str:
    return "".join(format(v % 2**bitwidth, f"0{bitwidth}b") for v in values)


def unpack(bits: str, bitwidth: int) -> list[int]:
    return [
        LogicArray(bits[i : i + bitwidth]).to_signed()
        for i in range(0, len(bits), bitwidth)
    ]


def reference(
    data: list[int],
    num_inputs: int,
    lut_exp: list[int],
    lut_recip: list[int],
    recip_addr: int,
    shift: int,
    z_y: int,
    bitwidth_out: int,
) -> list[int]:
    minimum, maximum = -(2 ** (bitwidth_out - 1)), 2 ** (bitwidth_out - 1) - 1
    result = []
    for start in range(0, len(data), num_inputs):
        row = data[start : start + num_inputs]
        exp_val = [
            lut_exp[d] if d < len(lut_exp) else 0 for d in (max(row) - v for v in row)
        ]
        total = sum(exp_val)
        lead = total.bit_length() - 1
        recip = lut_recip[((total << recip_addr) >> lead) - 2**recip_addr]
        for value in exp_val:
            result.append(
                max(minimum, min(maximum, ((value * recip) >> (shift + lead)) + z_y))
            )
    return result


@cocotb.test()
@eai_testbench
async def softmax_tb(
    dut,
    bitwidth_in: int,
    bitwidth_out: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
    **_,
):
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
    dut.VEC_IN.value = 0
    cocotb.start_soon(Clock(dut.CLK_SYS, PERIOD_NS, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    for idx in range(8):
        dut.RSTN.value = idx % 2
        await ClockCycles(dut.CLK_SYS, 2)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    assert dut.DATA_VALID.value == 0
    assert dut.MOD_RDY.value == 1

    dut.DO_CALC.value = 1
    for _cycle in range(8):
        await ClockCycles(dut.CLK_SYS, 1)
        assert dut.DATA_VALID.value == 0
        assert dut.MOD_RDY.value == 1
    dut.DO_CALC.value = 0
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)
    assert dut.DATA_VALID.value == 0, "no valid result before the first run"
    dut.DO_CALC.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.DO_CALC.value = 0
    while dut.DATA_VALID.value != 1:
        await FallingEdge(dut.CLK_SYS)
    await ClockCycles(dut.CLK_SYS, 2)

    await FallingEdge(dut.CLK_SYS)
    dut.VEC_IN.value = LogicArray(pack(data_in[0], bitwidth_in))
    dut.DO_CALC.value = 1
    await FallingEdge(dut.MOD_RDY)
    await ClockCycles(dut.CLK_SYS, 3)
    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 0
    dut.EN.value = 0
    await ClockCycles(dut.CLK_SYS, 4)
    assert dut.DATA_VALID.value == 0
    await FallingEdge(dut.CLK_SYS)
    dut.EN.value = 1
    for _cycle in range(cycles + 4):
        await ClockCycles(dut.CLK_SYS, 1)
        await ReadOnly()
        assert dut.DATA_VALID.value == 0
        assert dut.MOD_RDY.value == 1

    for number, (data, reference_out) in enumerate(zip(data_in, expected)):
        hold_do_calc = number == len(data_in) - 1

        await FallingEdge(dut.CLK_SYS)
        dut.VEC_IN.value = LogicArray(pack(data, bitwidth_in))
        dut.DO_CALC.value = 1
        start = get_sim_time(unit="ns")
        if not hold_do_calc:
            await FallingEdge(dut.CLK_SYS)
            dut.DO_CALC.value = 0

        await RisingEdge(dut.DATA_VALID)
        stop = get_sim_time(unit="ns")
        await ReadOnly()
        result_at_valid = unpack(str(dut.DATA_OUT.value), bitwidth_out)
        assert result_at_valid == reference_out, f"input: {data}"
        assert int(stop - start) // PERIOD_NS == cycles + 1, (
            "one cycle from DO_CALC to the start of the calculation"
        )

        for _cycle in range(12):
            await ClockCycles(dut.CLK_SYS, 1)
            assert dut.DATA_VALID.value == 1
        assert unpack(str(dut.DATA_OUT.value), bitwidth_out) == reference_out

        await FallingEdge(dut.CLK_SYS)
        dut.EN.value = 0
        await ClockCycles(dut.CLK_SYS, 2)
        assert dut.DATA_VALID.value == 0
        await FallingEdge(dut.CLK_SYS)
        dut.EN.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        assert dut.DATA_VALID.value == 1
        assert unpack(str(dut.DATA_OUT.value), bitwidth_out) == reference_out

    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 0
    await FallingEdge(dut.CLK_SYS)
    dut.VEC_IN.value = LogicArray(pack(data_in[0], bitwidth_in))
    dut.DO_CALC.value = 1
    await FallingEdge(dut.CLK_SYS)
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    await ClockCycles(dut.CLK_SYS, 4)
    await FallingEdge(dut.CLK_SYS)
    dut.EN.value = 1
    for _cycle in range(cycles + 4):
        await ClockCycles(dut.CLK_SYS, 1)
        await ReadOnly()
        assert dut.DATA_VALID.value == 0
        assert dut.MOD_RDY.value == 1

    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 1
    await FallingEdge(dut.CLK_SYS)
    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 0
    assert dut.DATA_VALID.value == 0
    assert dut.MOD_RDY.value == 0
    await RisingEdge(dut.DATA_VALID)
    await ReadOnly()
    assert unpack(str(dut.DATA_OUT.value), bitwidth_out) == expected[0]


TEMPLATE_LUT_EXP = [16, 12, 10, 8, 6, 5, 4, 3, 2, 2, 1, 1, 1, 1]
TEMPLATE_LUT_RECIP = [64, 61, 57, 54, 52, 49, 47, 45, 43, 41, 40, 38, 37, 36, 35, 34]


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with the parameters and the tables which softmax.v contains."""
    bitwidth, num_inputs, num_rows, recip_addr, shift = 8, 3, 2, 4, 4
    layer = Softmax(total_bits=8, frac_bits=2, exp_frac_bits=4)
    assert TEMPLATE_LUT_EXP == layer.lut_exp
    assert TEMPLATE_LUT_RECIP == layer.lut_recip
    rng = np.random.default_rng(0)
    data = [rng.integers(-12, 12, num_rows * num_inputs).tolist() for _ in range(4)]

    cocotb_test_fixture.write(
        {
            "bitwidth_in": bitwidth,
            "bitwidth_out": bitwidth,
            "data_in": data,
            "expected": [
                reference(
                    d,
                    num_inputs,
                    TEMPLATE_LUT_EXP,
                    TEMPLATE_LUT_RECIP,
                    recip_addr,
                    shift,
                    0,
                    bitwidth,
                )
                for d in data
            ],
            "cycles": computation_cycles(num_inputs, num_rows),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(softmax, "verilog/softmax.v")
    cocotb_test_fixture.add_srcs_from_package(
        multipliers, "verilog/mult_dsp_unsigned.v"
    )
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "SOFTMAX",
        files=[Path(str(files(softmax))) / "verilog/softmax.v"],
    )
    cocotb_test_fixture.run(params={}, defines={})


def build_and_run(
    fixture: CocotbTestFixture,
    bitwidth_in: int,
    bitwidth_out: int,
    num_inputs: int,
    num_rows: int,
    bits_exp: int,
    bits_recip: int,
    recip_addr: int,
    shift: int,
    lut_exp: list[int],
    lut_recip: list[int],
    z_y: int,
    data: list[list[int]],
    use_lut_mult: bool = False,
) -> None:
    build_dir = fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="softmax",
        id="0",
        params={
            "BITWIDTH_IN": bitwidth_in,
            "BITWIDTH_OUT": bitwidth_out,
            "NUM_INPUTS": num_inputs,
            "NUM_ROWS": num_rows,
            "BITS_EXP": bits_exp,
            "BITS_RECIP": bits_recip,
            "RECIP_ADDR": recip_addr,
            "SHIFT": shift,
            "Z_Y": z_y,
            "LUT_EXP": lut_exp,
            "LUT_RECIP": lut_recip,
        },
        packages=["softmax"],
        path2save=build_dir,
        use_lut_mult=use_lut_mult,
    )
    multiplier = "mult_lut_unsigned" if use_lut_mult else "mult_dsp_unsigned"
    adders = ["adder_full.v", "adder_half.v"] if use_lut_mult else []
    assert sorted(file.name for file in build_dir.glob("*.v")) == sorted(
        [f"{multiplier}.v", "softmax_0.v", *adders]
    )

    fixture.write(
        {
            "bitwidth_in": bitwidth_in,
            "bitwidth_out": bitwidth_out,
            "data_in": data,
            "expected": [
                reference(
                    d,
                    num_inputs,
                    lut_exp,
                    lut_recip,
                    recip_addr,
                    shift,
                    z_y,
                    bitwidth_out,
                )
                for d in data
            ],
            "cycles": computation_cycles(num_inputs, num_rows),
        }
    )
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(fixture, "SOFTMAX_0")
    fixture.run(params={}, defines={})


@pytest.mark.simulation
def test_build(cocotb_test_fixture: CocotbTestFixture) -> None:
    """Arbitrary tables, different bitwidths, an offset and the LUT multiplier."""
    bitwidth_in, bitwidth_out, num_inputs, num_rows = 6, 10, 5, 3
    bits_exp, bits_recip, recip_addr = 6, 9, 3
    rng = np.random.default_rng(1)
    lut_exp = [63] + rng.integers(0, 2**bits_exp, 39).tolist()
    lut_recip = rng.integers(0, 2**bits_recip, 2**recip_addr).tolist()
    data = [
        rng.integers(
            -(2 ** (bitwidth_in - 1)), 2 ** (bitwidth_in - 1), num_rows * num_inputs
        ).tolist()
        for _ in range(5)
    ]
    build_and_run(
        cocotb_test_fixture,
        bitwidth_in=bitwidth_in,
        bitwidth_out=bitwidth_out,
        num_inputs=num_inputs,
        num_rows=num_rows,
        bits_exp=bits_exp,
        bits_recip=bits_recip,
        recip_addr=recip_addr,
        shift=2,
        lut_exp=lut_exp,
        lut_recip=lut_recip,
        z_y=-7,
        data=data,
        use_lut_mult=True,
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "lut_value, recip_value, shift, z_y",
    [
        (15, 255, 0, 31),
        (1, 0, 0, -32),
        (15, 128, 5, 0),
    ],
)
def test_worst_case(
    cocotb_test_fixture: CocotbTestFixture,
    lut_value: int,
    recip_value: int,
    shift: int,
    z_y: int,
) -> None:
    """Full tables, largest distances and saturation."""
    bitwidth_in, recip_addr = 4, 2
    build_and_run(
        cocotb_test_fixture,
        bitwidth_in=bitwidth_in,
        bitwidth_out=6,
        num_inputs=4,
        num_rows=2,
        bits_exp=4,
        bits_recip=8,
        recip_addr=recip_addr,
        shift=shift,
        lut_exp=[lut_value] * 2**bitwidth_in,
        lut_recip=[recip_value] * 2**recip_addr,
        z_y=z_y,
        data=[[-8, 7, 7, -8, 0, 0, 0, 0], [7, -8, 3, -1, -8, -8, -8, 7]],
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "total_bits, frac_bits, in_features, num_rows, exp_frac_bits",
    [
        (8, 4, 4, 1, None),
        (8, 2, 5, 3, None),
        (6, 3, 3, 2, 5),
        (10, 6, 8, 1, None),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    total_bits: int,
    frac_bits: int,
    in_features: int,
    num_rows: int,
    exp_frac_bits: int | None,
) -> None:
    layer = Softmax(
        total_bits=total_bits,
        frac_bits=frac_bits,
        num_rows=num_rows,
        exp_frac_bits=exp_frac_bits,
    )
    assert layer.lut_recip == recip_table(layer.recip_addr, 2 ** (frac_bits + 4))
    step = 2.0**-frac_bits
    rng = np.random.default_rng(2)
    limit = 2 ** (total_bits - 1)
    data = [
        rng.integers(-limit, limit, num_rows * in_features).tolist() for _ in range(6)
    ]
    inputs = torch.tensor(data, dtype=torch.float32).reshape(
        len(data), num_rows, in_features
    )
    with torch.no_grad():
        outputs = layer(inputs * step) / step
    expected = [row.reshape(-1).round().int().tolist() for row in outputs]
    assert len({v for row in expected for v in row}) > 2

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design("1").save_to(build_dir, take_vhdl=False)

    cocotb_test_fixture.write(
        {
            "bitwidth_in": total_bits,
            "bitwidth_out": total_bits,
            "data_in": data,
            "expected": expected,
            "cycles": computation_cycles(in_features, num_rows),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "SOFTMAX_1")
    cocotb_test_fixture.run(params={}, defines={})
