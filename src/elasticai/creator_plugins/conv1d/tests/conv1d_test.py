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

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams, int_converter
from elasticai.creator.nn.fixed_point.conv1d.layer.conv1d import Conv1d
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import conv1d, mac, multipliers
from elasticai.creator_plugins.conv1d.utils import load_and_plugin
from elasticai.creator_plugins.mac.utils import estimate_bits_oversize

PERIOD_NS = 2


def pack(values: list[int], bitwidth: int) -> str:
    return "".join(format(v % 2**bitwidth, f"0{bitwidth}b") for v in values)


def unpack(bits: str, bitwidth: int) -> list[int]:
    return [
        LogicArray(bits[i : i + bitwidth]).to_signed()
        for i in range(0, len(bits), bitwidth)
    ]


def reference(
    weights: list[list[list[int]]],
    bias: list[int],
    data: list[list[int]],
    bitwidth: int,
    scale_bias: int,
    scale_dout: int,
    stride: int = 1,
) -> list[int]:
    minimum, maximum = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    round_half = (1 << scale_dout) >> 1
    kernel_size = len(weights[0][0])
    positions = (len(data[0]) - kernel_size) // stride + 1
    result = []
    for out_weights, out_bias in zip(weights, bias):
        for position in range(positions):
            total = out_bias * 2**scale_bias + sum(
                weight * channel[position * stride + k]
                for channel, kernel in zip(data, out_weights)
                for k, weight in enumerate(kernel)
            )
            result.append(
                max(minimum, min(maximum, (total + round_half) >> scale_dout))
            )
    return result


def pool_reference(
    values: list[int], ch_out: int, mode: int, size: int, step: int | None = None
) -> list[int]:
    """Pools the results of each output channel, the last values which do not fill a window are ignored.

    :param values: Results as [CH_OUT][L_OUT]
    :param mode: 0: none, 1: maximum, 2: average (rounded down)
    :param size: Size of the windows
    :param step: Step between two windows, default: size
    """
    if mode == 0:
        return list(values)
    length = len(values) // ch_out
    result = []
    for channel in range(ch_out):
        row = values[channel * length : (channel + 1) * length]
        for start in range(0, length - size + 1, size if step is None else step):
            window = row[start : start + size]
            result.append(max(window) if mode == 1 else sum(window) // size)
    return result


def computation_cycles(
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    stride: int = 1,
) -> int:
    positions = (length - kernel_size) // stride + 1
    return ch_out * positions * ch_in * kernel_size // num_mult + 2


def random_values(rng: np.random.Generator, bitwidth: int, shape) -> list:
    return rng.integers(-(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1), shape).tolist()


def flatten(values: list) -> list[int]:
    return np.asarray(values).reshape(-1).tolist()


def start_clock(dut) -> None:
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
    dut.VEC_IN.value = 0
    if hasattr(dut, "PARAM_WE"):
        dut.PARAM_WE.value = 0
        dut.PARAM_ADR.value = 0
        dut.PARAM_DIN.value = 0
    cocotb.start_soon(Clock(dut.CLK_SYS, PERIOD_NS, unit="ns").start())


async def run_conv1d(
    dut,
    bitwidth: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
) -> None:
    dut.EN.value = 0
    dut.DO_CALC.value = 0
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
    dut.VEC_IN.value = LogicArray(pack(data_in[0], bitwidth))
    dut.DO_CALC.value = 1
    await FallingEdge(dut.DATA_VALID)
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
        dut.VEC_IN.value = LogicArray(pack(data, bitwidth))
        dut.DO_CALC.value = 1
        if not hold_do_calc:
            await FallingEdge(dut.CLK_SYS)
            dut.DO_CALC.value = 0
        await FallingEdge(dut.DATA_VALID)
        start = get_sim_time(unit="ns")

        await RisingEdge(dut.DATA_VALID)
        stop = get_sim_time(unit="ns")
        await ReadOnly()
        result_at_valid = unpack(str(dut.DATA_OUT.value), bitwidth)
        assert result_at_valid == reference_out, f"input: {data}"
        assert int(stop - start) // PERIOD_NS == cycles

        for _cycle in range(12):
            await ClockCycles(dut.CLK_SYS, 1)
            assert dut.DATA_VALID.value == 1
        assert unpack(str(dut.DATA_OUT.value), bitwidth) == reference_out

        await FallingEdge(dut.CLK_SYS)
        dut.EN.value = 0
        await ClockCycles(dut.CLK_SYS, 2)
        assert dut.DATA_VALID.value == 0
        await FallingEdge(dut.CLK_SYS)
        dut.EN.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        assert dut.DATA_VALID.value == 1
        assert unpack(str(dut.DATA_OUT.value), bitwidth) == reference_out

    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 0
    await FallingEdge(dut.CLK_SYS)
    dut.VEC_IN.value = LogicArray(pack(data_in[0], bitwidth))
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
    assert unpack(str(dut.DATA_OUT.value), bitwidth) == expected[0]
    await ClockCycles(dut.CLK_SYS, 1)


@cocotb.test()
@eai_testbench
async def conv1d_tb(
    dut,
    bitwidth: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
    **_,
):
    start_clock(dut)
    await run_conv1d(dut, bitwidth, data_in, expected, cycles)


def add_template_roms(
    fixture: CocotbTestFixture,
    bitwidth: int,
    weights: list[int],
    bias: list[int],
    num_mult: int = 1,
) -> None:
    from elasticai.creator_plugins.linear.utils import _load_and_plugin

    converter = int_converter(total_bits=bitwidth, signed=True)
    build_dir = fixture.get_artifact_dir() / "verilog"
    for name, values, num_parallel, aligned in (
        ("weights", weights, num_mult, 1),
        ("bias", bias, 1, 0),
    ):
        _load_and_plugin(
            type="lutrom_single_port",
            id="",
            params={
                "BITWIDTH": bitwidth,
                "ROMWIDTH": len(values),
                "NUM_PARALLEL": num_parallel,
                "ALIGNED": aligned,
                "LUTROM_DATA": converter.integer_to_decimal_string_array_verilog(
                    values
                ),
            },
            packages=["bram"],
            path2save=build_dir,
            module_name=f"lutrom_{name}",
        )
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")


TEMPLATE_WEIGHTS = [[-12, 11, -10, 9], [-8, 7, -6, 5], [-4, 3, -2, 1]]
TEMPLATE_BIAS = [3, 2, 1]


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with its default parameters and the weights and bias of the two ROM modules."""
    bitwidth, ch_in, ch_out, kernel_size, length = 8, 2, len(TEMPLATE_BIAS), 2, 6
    weights = [
        [row[c * kernel_size : (c + 1) * kernel_size] for c in range(ch_in)]
        for row in TEMPLATE_WEIGHTS
    ]
    rng = np.random.default_rng(0)
    data = [rng.integers(-8, 8, (ch_in, length)).tolist() for _ in range(4)]

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                reference(weights, TEMPLATE_BIAS, d, bitwidth, 0, 0) for d in data
            ],
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult=1
            ),
        }
    )
    cocotb_test_fixture.clear_srcs()
    add_template_roms(
        cocotb_test_fixture, bitwidth, flatten(TEMPLATE_WEIGHTS), TEMPLATE_BIAS
    )
    cocotb_test_fixture.add_srcs_from_package(conv1d, "verilog/conv1d_array.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "CONV1D_ARRAY",
        files=[Path(str(files(conv1d))) / "verilog/conv1d_array.v"],
    )
    cocotb_test_fixture.run(params={}, defines={})


def build_and_run(
    fixture: CocotbTestFixture,
    bitwidth: int,
    length: int,
    weights: list[list[list[int]]],
    bias: list[int],
    num_mult: int,
    scale: int,
    data: list[list[list[int]]],
    stride: int = 1,
    estimate_oversize: bool = False,
    pool_mode: int = 0,
    pool_size: int = 1,
    pool_step: int | None = None,
) -> None:
    ch_out, ch_in, kernel_size = np.asarray(weights).shape
    converter = int_converter(total_bits=bitwidth, signed=True)
    build_dir = fixture.get_artifact_dir() / "verilog"
    oversize = {}
    if estimate_oversize:
        oversize["BITS_OVERSIZE"] = estimate_bits_oversize(
            weights=[flatten(kernels) for kernels in weights],
            bias=bias,
            bitwidth=bitwidth,
            bits_scale_bias=scale,
            bits_scale_dout=scale,
        )
    load_and_plugin(
        type="conv1d_array",
        id="0",
        params=oversize
        | {
            "BITWIDTH": bitwidth,
            "LENGTH": length,
            "CH_IN": ch_in,
            "CH_OUT": ch_out,
            "KERNEL_SIZE": kernel_size,
            "STRIDE": stride,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": scale,
            "BITS_SCALE_DOUT": scale,
            "POOL_MODE": pool_mode,
            "POOL_SIZE": pool_size,
            "POOL_STEP": pool_size if pool_step is None else pool_step,
            "WEIGHTS": converter.integer_to_decimal_string_array_verilog(
                flatten(weights)
            ),
            "BIAS": converter.integer_to_decimal_string_array_verilog(bias),
        },
        packages=["conv1d"],
        path2save=build_dir,
    )
    assert sorted(file.name for file in build_dir.glob("*.v")) == [
        "conv1d_array_0.v",
        "lutrom_single_port_0_bias.v",
        "lutrom_single_port_0_weights.v",
        "mac_core.v",
        "mult_dsp_signed.v",
    ]

    fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                pool_reference(
                    reference(weights, bias, d, bitwidth, scale, scale, stride),
                    ch_out,
                    pool_mode,
                    pool_size,
                    pool_step,
                )
                for d in data
            ],
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            ),
        }
    )
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(fixture, "CONV1D_ARRAY_0")
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (12, 3, 4, 4, 15, 4, 3),
    ],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    stride: int,
) -> None:
    rng = np.random.default_rng(1)
    scale = bitwidth - 2
    build_and_run(
        cocotb_test_fixture,
        bitwidth=bitwidth,
        length=length,
        weights=random_values(rng, bitwidth - 2, (ch_out, ch_in, kernel_size)),
        bias=random_values(rng, bitwidth, ch_out),
        num_mult=num_mult,
        scale=scale,
        data=[random_values(rng, bitwidth, (ch_in, length)) for _ in range(5)],
        stride=stride,
    )


@pytest.mark.simulation
@pytest.mark.parametrize("estimate_oversize", [False, True])
@pytest.mark.parametrize(
    "ch_in, ch_out, kernel_size, length, num_mult",
    [
        (1, 2, 4, 6, 1),
        (2, 3, 3, 3, 6),
    ],
)
def test_worst_case(
    cocotb_test_fixture: CocotbTestFixture,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    estimate_oversize: bool,
) -> None:
    """Largest possible sums in both directions must saturate, not wrap around."""
    bitwidth, minimum, maximum = 8, -128, 127
    extremes = [(minimum, maximum)[o % 2] for o in range(ch_out)]
    data = [[[value] * length for _ in range(ch_in)] for value in (minimum, maximum, 0)]
    build_and_run(
        cocotb_test_fixture,
        bitwidth=bitwidth,
        length=length,
        weights=[[[value] * kernel_size] * ch_in for value in extremes],
        bias=extremes,
        num_mult=num_mult,
        scale=bitwidth - 1,
        data=data,
        estimate_oversize=estimate_oversize,
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, frac_bits, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (8, 5, 1, 2, 3, 8, 1, 1),
        (10, 7, 3, 4, 4, 11, 4, 1),
        (10, 7, 3, 4, 4, 15, 4, 3),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    frac_bits: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    stride: int,
) -> None:
    fxp = FxpParams(total_bits=bitwidth, frac_bits=frac_bits, signed=True)
    arithmetic = FxpArithmetic(fxp_params=fxp)
    torch.manual_seed(2)
    layer = Conv1d(
        total_bits=bitwidth,
        frac_bits=frac_bits,
        in_channels=ch_in,
        out_channels=ch_out,
        kernel_size=kernel_size,
        stride=stride,
    )
    with torch.no_grad():
        layer.weight.uniform_(-0.6, 0.6)
        assert layer.bias is not None
        layer.bias.uniform_(-1.0, 1.0)
    layer.eval()

    rng = np.random.default_rng(3)
    data = [random_values(rng, bitwidth, (ch_in, length)) for _ in range(8)]
    inputs = torch.tensor(data, dtype=torch.float32) * fxp.minimum_step_as_rational
    with torch.no_grad():
        outputs = layer(inputs) / fxp.minimum_step_as_rational
    expected = [flatten(output.int().tolist()) for output in outputs]
    limits = (arithmetic.minimum_as_integer, arithmetic.maximum_as_integer)
    not_saturated = [v for row in expected for v in row if v not in limits]
    assert len(not_saturated) > len(flatten(expected)) // 2

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design("1").save_to(build_dir, take_vhdl=False, num_mult=num_mult)

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": expected,
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            ),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "CONV1D_ARRAY_1")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, kernel_size, length, num_mult, stride, pool_mode, pool_size, pool_step",
    [
        (
            8,
            2,
            3,
            4,
            20,
            2,
            2,
            1,
            2,
            None,
        ),  # maximum, one result does not fill a window
        (8, 2, 3, 4, 20, 2, 2, 2, 4, None),  # average
        (8, 1, 8, 8, 196, 2, 6, 1, 6, None),  # sizes of the MNIST network
        (8, 2, 3, 4, 20, 2, 2, 1, 3, 1),  # overlapping windows
        (8, 2, 3, 4, 20, 2, 2, 1, 2, 3),  # gaps between the windows
        (8, 1, 2, 3, 14, 1, 1, 1, 5, 2),  # window of 5 with step 2, three windows open
    ],
)
def test_pooling(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    stride: int,
    pool_mode: int,
    pool_size: int,
    pool_step: int | None,
) -> None:
    """The results are pooled while they are computed."""
    rng = np.random.default_rng(1)
    scale = bitwidth - 2
    build_and_run(
        cocotb_test_fixture,
        bitwidth=bitwidth,
        length=length,
        weights=random_values(rng, bitwidth - 2, (ch_out, ch_in, kernel_size)),
        bias=random_values(rng, bitwidth, ch_out),
        num_mult=num_mult,
        scale=scale,
        data=[random_values(rng, bitwidth, (ch_in, length)) for _ in range(4)],
        stride=stride,
        pool_mode=pool_mode,
        pool_size=pool_size,
        pool_step=pool_step,
    )
