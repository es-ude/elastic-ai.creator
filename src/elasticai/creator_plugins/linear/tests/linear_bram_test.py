import os
from pathlib import Path

import cocotb
import numpy as np
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from cocotb.types import LogicArray

from elasticai.creator.arithmetic import int_converter
from elasticai.creator.nn.fixed_point.linear import Linear
from elasticai.creator.testing import (
    CocotbTestFixture,
    all_within_tolerance,
    eai_testbench,
)
from elasticai.creator_plugins.bram.utils import write_mem_file
from elasticai.creator_plugins.linear.utils import (
    build_parameter_memory,
    load_and_plugin,
)

from .linear_array_test import reconstruct_results

TOP_COMPARE = "LINEAR_COMPARE"
IS_COMPARE_TOP = os.environ.get("COCOTB_TOPLEVEL") == TOP_COMPARE

SIZES = [
    (8, 4, 3, 1),
    (8, 4, 3, 2),
    (8, 4, 1, 1),
    (8, 4, 1, 2),
    (6, 2, 1, 1),
    (8, 2, 1, 2),
    (8, 3, 5, 1),
    (12, 40, 8, 2),
]


def model_linear(
    weights: list[list[int]],
    bias: list[int],
    data: list[list[int]],
    bitwidth: int,
    frac_bits: int,
) -> list[list[int]]:
    minimum, maximum = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    return [
        [
            max(
                minimum,
                min(
                    maximum,
                    (
                        (offset << frac_bits)
                        + sum(w * x for w, x in zip(row, sample))
                        + ((1 << frac_bits) >> 1)
                    )
                    >> frac_bits,
                ),
            )
            for row, offset in zip(weights, bias)
        ]
        for sample in data
    ]


def apply_data(dut, bitwidth: int, data: list[int]) -> None:
    conv = int_converter(total_bits=bitwidth, signed=True)
    dut.DATA_IN.value = LogicArray(
        "".join(conv.integer_to_binary_string_verilog(d).split("b")[-1] for d in data)
    )


async def run_once(
    dut,
    bitwidth: int,
    data: list[int],
    disturb: tuple[int, int] | None = None,
    holds_output: bool = False,
) -> tuple[int, list[int]]:
    """Runs one calculation.

    With disturb (wrong words for the first weight and the first bias), writing
    them is tried in the cycle which starts the MAC and while it runs.
    With holds_output, DATA_OUT has to keep the last result until DATA_VALID.
    """
    last_output = str(dut.DATA_OUT.value)
    apply_data(dut, bitwidth, data)
    dut.DO_CALC.value = 1
    await ClockCycles(dut.CLK_SYS, 1)
    if disturb is not None:
        dut.PARAM_ADR.value = 0
        dut.PARAM_DIN.value = disturb[0]
        dut.PARAM_WE.value = 1
    await ClockCycles(dut.CLK_SYS, 1)
    dut.DO_CALC.value = 0
    if disturb is not None:
        dut.PARAM_ADR.value = len(data)
        dut.PARAM_DIN.value = disturb[1]

    await FallingEdge(dut.DATA_VALID)
    num_clocks = 0
    await FallingEdge(dut.CLK_SYS)
    while dut.DATA_VALID.value != 1:
        if holds_output:
            assert str(dut.DATA_OUT.value) == last_output
        await FallingEdge(dut.CLK_SYS)
        num_clocks += 1
        if num_clocks == 1:
            dut.PARAM_WE.value = 0
    assert dut.MOD_RDY.value == 1

    await ClockCycles(dut.CLK_SYS, 2)
    result = reconstruct_results(bitwidth=bitwidth, result=dut.DATA_OUT.value)
    await ClockCycles(dut.CLK_SYS, 8)
    return num_clocks, result


async def write_parameters(dut, words: list[int]) -> None:
    for address, word in enumerate(words):
        dut.PARAM_ADR.value = address
        dut.PARAM_DIN.value = word
        dut.PARAM_WE.value = 1
        await ClockCycles(dut.CLK_SYS, 1)
    dut.PARAM_WE.value = 0
    await ClockCycles(dut.CLK_SYS, 2)


@cocotb.test(skip=IS_COMPARE_TOP)
@eai_testbench
async def linear_bram_tb(
    dut,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    data_in: list[list[int]],
    expected_in: list[list[int]],
    param_words: list[int],
    expected_after_write: list[list[int]],
    is_preloaded: bool = True,
    is_pipelined: bool = False,
):
    period_clk = 2

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.DATA_IN.value = 0
    dut.PARAM_WE.value = 0
    dut.PARAM_ADR.value = 0
    dut.PARAM_DIN.value = 0

    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    for idx in range(8):
        dut.RSTN.value = idx % 2
        await ClockCycles(dut.CLK_SYS, 2)
    dut.RSTN.value = 1

    await ClockCycles(dut.CLK_SYS, 2)
    assert dut.DATA_VALID.value == 0
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)
    assert dut.DATA_VALID.value == 1

    num_cycles = size_output * (size_input // num_mult + 1) + (3 if is_pipelined else 2)

    async def check(expected: list[list[int]]) -> None:
        for data, expected_batch in zip(data_in, expected, strict=True):
            num_clocks, result = await run_once(
                dut, bitwidth, data, holds_output=is_pipelined
            )
            assert num_clocks == num_cycles
            if not all_within_tolerance(result=result, expected=expected_batch, tol=0):
                print(f"data: {data}")
                print(f"result: {result}")
                print(f"expected: {expected_batch}")
                assert False

    if expected_in:
        await check(expected_in)

    if param_words:
        dut.EN.value = 0
        await ClockCycles(dut.CLK_SYS, 2)
        assert dut.DATA_VALID.value == 0
        assert dut.MOD_RDY.value == 1
        await write_parameters(dut, param_words)
        dut.EN.value = 1
        await ClockCycles(dut.CLK_SYS, 4)
        await check(expected_after_write)

        wrong_words = (
            param_words[0] ^ ((1 << bitwidth) - 1),
            param_words[size_input] ^ ((1 << bitwidth) - 1),
        )
        _, result = await run_once(
            dut, bitwidth, data_in[0], wrong_words, holds_output=is_pipelined
        )
        assert result == expected_after_write[0]
        await check(expected_after_write)


async def start_run(dut, bitwidth: int, data: list[int], num_high: int = 2) -> None:
    apply_data(dut, bitwidth, data)
    dut.DO_CALC.value = 1
    await ClockCycles(dut.CLK_SYS, num_high)
    dut.DO_CALC.value = 0


async def measure(dut, prefix: str, bitwidth: int) -> tuple[int, list[int]]:
    """Cycles and result of one of both designs."""
    data_valid = getattr(dut, f"{prefix}_DATA_VALID")
    if data_valid.value == 1:
        await FallingEdge(data_valid)
    else:
        await ClockCycles(dut.CLK_SYS, 2)
    num_clocks = 0
    await FallingEdge(dut.CLK_SYS)
    while data_valid.value != 1:
        await FallingEdge(dut.CLK_SYS)
        num_clocks += 1
    await ClockCycles(dut.CLK_SYS, 1)
    data_out = getattr(dut, f"{prefix}_DATA_OUT").value
    return num_clocks, reconstruct_results(bitwidth=bitwidth, result=data_out)


@cocotb.test(skip=not IS_COMPARE_TOP)
@eai_testbench
async def linear_equivalence_tb(
    dut,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    data_in: list[list[int]],
    expected_in: list[list[int]],
    is_pipelined: bool,
):
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.DATA_IN.value = 0

    cocotb.start_soon(Clock(dut.CLK_SYS, 2, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)

    num_cycles_array = size_input * size_output // num_mult + 2 + is_pipelined
    num_cycles_bram = size_output * (size_input // num_mult + 1) + 2 + is_pipelined

    async def run(data: list[int], expected: list[int], num_high: int = 2) -> None:
        array = cocotb.start_soon(measure(dut, "ARRAY", bitwidth))
        bram = cocotb.start_soon(measure(dut, "BRAM", bitwidth))
        pulse = cocotb.start_soon(start_run(dut, bitwidth, data, num_high))
        assert await array == (num_cycles_array, expected)
        assert await bram == (num_cycles_bram, expected)
        for _ in range(num_cycles_bram):
            await FallingEdge(dut.CLK_SYS)
            assert dut.ARRAY_DATA_VALID.value == 1
            assert dut.BRAM_DATA_VALID.value == 1
        await pulse

    def check_after_abort(prefix: str, delay: int) -> None:
        """Valid only if the run was complete before EN went low."""
        if getattr(dut, f"{prefix}_DATA_VALID").value == 1:
            assert delay > 1
            data_out = getattr(dut, f"{prefix}_DATA_OUT").value
            assert reconstruct_results(bitwidth, data_out) == expected_in[0]

    for num_high in (2, 1, 3, 2 * num_cycles_bram + 5):
        for data, expected in zip(data_in, expected_in, strict=True):
            await run(data, expected, num_high)
            await ClockCycles(dut.CLK_SYS, 3)

    for signal in (dut.EN, dut.RSTN):
        for delay in sorted({1, num_cycles_bram // 2, num_cycles_bram - 1}):
            await start_run(dut, bitwidth, data_in[0])
            await ClockCycles(dut.CLK_SYS, delay)
            signal.value = 0
            await ClockCycles(dut.CLK_SYS, 4)
            if signal is dut.EN:
                assert dut.ARRAY_DATA_VALID.value == 0
                assert dut.BRAM_DATA_VALID.value == 0
            signal.value = 1
            await ClockCycles(dut.CLK_SYS, 4)
            if signal is dut.EN:
                check_after_abort("ARRAY", delay)
                check_after_abort("BRAM", delay)
            await run(data_in[1], expected_in[1])
            await ClockCycles(dut.CLK_SYS, 4)


def random_parameters(
    rng: np.random.Generator, bitwidth: int, size_input: int, size_output: int
) -> tuple[list[list[int]], list[int]]:
    minimum, maximum = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    limit = max(1, maximum // size_input)
    weights = rng.integers(-limit, limit + 1, size=(size_output, size_input))
    bias = rng.integers(minimum, maximum + 1, size=size_output)
    return weights.tolist(), bias.tolist()


def random_data(
    rng: np.random.Generator, bitwidth: int, size_input: int
) -> list[list[int]]:
    return rng.integers(
        -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1), size=(4, size_input)
    ).tolist()


def build_and_run(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    frac_bits: int,
    preload: list[int] | None,
    data_in: list[list[int]],
    expected_in: list[list[int]],
    param_words: list[int] | None,
    expected_after_write: list[list[int]],
    is_pipelined: bool = False,
) -> None:
    build_dir = cocotb_test_fixture.get_artifact_dir().resolve() / "verilog"
    bram_path = ""
    if preload:
        bram_path = "linear_bram_0_params.mem"
        write_mem_file(
            cocotb_test_fixture.get_artifact_dir() / bram_path,
            data=preload,
            bitwidth=bitwidth,
        )
    params = {
        "BITWIDTH": bitwidth,
        "NUM_MULT": num_mult,
        "SIZE_INPUT": size_input,
        "SIZE_OUTPUT": size_output,
        "BITS_SCALE_BIAS": frac_bits,
        "BITS_SCALE_DOUT": frac_bits,
    }
    types = ["linear_bram"] + (["linear_bram_pipelined"] if is_pipelined else [])
    for type_name in types:
        load_and_plugin(
            type=type_name,
            id="0",
            params=params | {"BRAM_PATH": bram_path},
            packages=["linear"],
            path2save=build_dir,
        )
    files_available = sorted(file.name for file in build_dir.glob("*.v"))
    assert files_available == sorted(
        [f"{type_name}_0.v" for type_name in types]
        + ["bram_dual.v", "mac_bram.v", "mac_core.v", "mult_dsp_signed.v"]
    )

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "expected_in": expected_in,
            "param_words": param_words or [],
            "expected_after_write": expected_after_write,
            "is_pipelined": is_pipelined,
        }
    )
    cocotb_test_fixture.set_top_module_name(f"{types[-1].upper()}_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, size_input, size_output, num_mult", SIZES)
def test_preloaded_parameters(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    rng = np.random.default_rng(size_input * size_output + num_mult)
    frac_bits = bitwidth // 2
    weights, bias = random_parameters(rng, bitwidth, size_input, size_output)
    data_in = random_data(rng, bitwidth, size_input)

    build_and_run(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        frac_bits,
        preload=build_parameter_memory(weights, bias, bitwidth, num_mult),
        data_in=data_in,
        expected_in=model_linear(weights, bias, data_in, bitwidth, frac_bits),
        param_words=None,
        expected_after_write=[],
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, size_input, size_output, num_mult", SIZES)
@pytest.mark.parametrize("is_preloaded", [True, False])
def test_written_parameters(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    is_preloaded: bool,
) -> None:
    rng = np.random.default_rng(size_input * size_output + num_mult)
    frac_bits = bitwidth // 2
    weights0, bias0 = random_parameters(rng, bitwidth, size_input, size_output)
    weights1, bias1 = random_parameters(rng, bitwidth, size_input, size_output)
    data_in = random_data(rng, bitwidth, size_input)

    preload = build_parameter_memory(weights0, bias0, bitwidth, num_mult)
    expected_in = model_linear(weights0, bias0, data_in, bitwidth, frac_bits)
    build_and_run(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        frac_bits,
        preload=preload if is_preloaded else None,
        data_in=data_in,
        expected_in=expected_in if is_preloaded else [],
        param_words=build_parameter_memory(weights1, bias1, bitwidth, num_mult),
        expected_after_write=model_linear(
            weights1, bias1, data_in, bitwidth, frac_bits
        ),
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 2, 1),
        (8, 16, 3, 2),
    ],
)
def test_limits(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    minimum, maximum = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    frac_bits = bitwidth - 1
    extremes = [minimum, maximum, minimum][:size_output]
    weights = [[value] * size_input for value in extremes]
    data_in = [
        [maximum] * size_input,
        [minimum] * size_input,
        [(maximum, minimum)[i % 2] for i in range(size_input)],
        [i + 1 for i in range(size_input)],
    ]

    build_and_run(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        frac_bits,
        preload=build_parameter_memory(weights, extremes, bitwidth, num_mult),
        data_in=data_in,
        expected_in=model_linear(weights, extremes, data_in, bitwidth, frac_bits),
        param_words=None,
        expected_after_write=[],
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 2, 1),
        (12, 40, 8, 2),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    rng = np.random.default_rng(size_input)
    frac_bits = bitwidth // 2
    weights, bias = random_parameters(rng, bitwidth, size_input, size_output)
    data_in = random_data(rng, bitwidth, size_input)

    layer = Linear(
        in_features=size_input,
        out_features=size_output,
        total_bits=bitwidth,
        frac_bits=frac_bits,
    )
    step = 2**-frac_bits
    layer.weight = torch.nn.Parameter(torch.tensor(weights) * step)
    layer.bias = torch.nn.Parameter(torch.tensor(bias) * step)
    layer.eval()
    with torch.no_grad():
        expected = layer(torch.tensor(data_in) * step) / step

    weights_q, bias_q = layer.get_params_quant()
    build_and_run(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        frac_bits,
        preload=build_parameter_memory(weights_q, bias_q, bitwidth, num_mult),
        data_in=data_in,
        expected_in=expected.int().tolist(),
        param_words=None,
        expected_after_write=[],
    )


def build_top(
    bitwidth: int, num_mult: int, size_input: int, size_output: int, variant: str = ""
) -> str:
    def zeros(width: int) -> str:
        return f"{{{width}{{1'b0}}}}"

    def address_width(depth: int) -> int:
        return (max(depth, 2) - 1).bit_length()

    width_in = size_input * bitwidth
    width_out = size_output * bitwidth
    outputs = ",\n".join(
        f"    output wire [{width_out - 1}:0] {prefix}_DATA_OUT,\n"
        f"    output wire {prefix}_DATA_VALID,\n"
        f"    output wire {prefix}_MOD_RDY"
        for prefix in ("ARRAY", "BRAM")
    )

    def instance(prefix: str, extra_ports: str = "") -> str:
        return (
            f"    LINEAR_{prefix}{variant}_0 DUT_{prefix} (\n"
            "        .CLK_SYS(CLK_SYS), .RSTN(RSTN), .EN(EN), .DO_CALC(DO_CALC),\n"
            "        .DATA_IN(DATA_IN),\n"
            f"        .DATA_OUT({prefix}_DATA_OUT),\n"
            f"        .DATA_VALID({prefix}_DATA_VALID),\n"
            f"        .MOD_RDY({prefix}_MOD_RDY){extra_ports}\n"
            "    );\n"
        )

    address_bits = address_width(size_output * (size_input + num_mult))
    no_writes = (
        f",\n        .PARAM_WE(1'b0),\n"
        f"        .PARAM_ADR({zeros(address_bits)}),\n"
        f"        .PARAM_DIN({zeros(bitwidth)})"
    )
    return (
        f"module {TOP_COMPARE} (\n"
        "    input wire CLK_SYS,\n"
        "    input wire RSTN,\n"
        "    input wire EN,\n"
        "    input wire DO_CALC,\n"
        f"    input wire [{width_in - 1}:0] DATA_IN,\n"
        f"{outputs}\n"
        ");\n" + instance("ARRAY") + instance("BRAM", no_writes) + "endmodule\n"
    )


def build_designs(
    build_dir: Path,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    frac_bits: int,
    weights: list[list[int]],
    bias: list[int],
    is_pipelined: bool,
) -> None:
    conv = int_converter(total_bits=bitwidth, signed=True)
    params = {
        "BITWIDTH": bitwidth,
        "NUM_MULT": num_mult,
        "SIZE_INPUT": size_input,
        "SIZE_OUTPUT": size_output,
        "BITS_SCALE_BIAS": frac_bits,
        "BITS_SCALE_DOUT": frac_bits,
    }
    load_and_plugin(
        type="linear_array",
        id="0",
        params=params
        | {
            "WEIGHTS": conv.integer_to_decimal_string_array_verilog(
                [value for row in weights for value in row]
            ),
            "BIAS": conv.integer_to_decimal_string_array_verilog(bias),
        },
        packages=["linear"],
        path2save=build_dir,
    )

    bram_path = "linear_bram_0_params.mem"
    write_mem_file(
        build_dir.parent / bram_path,
        data=build_parameter_memory(weights, bias, bitwidth, num_mult),
        bitwidth=bitwidth,
    )
    load_and_plugin(
        type="linear_bram",
        id="0",
        params=params | {"BRAM_PATH": bram_path},
        packages=["linear"],
        path2save=build_dir,
    )
    if is_pipelined:
        for type_name in ("linear_array_pipelined", "linear_bram_pipelined"):
            load_and_plugin(
                type=type_name,
                id="0",
                params=params,
                packages=["linear"],
                path2save=build_dir,
            )
    (build_dir / "linear_compare.v").write_text(
        build_top(
            bitwidth,
            num_mult,
            size_input,
            size_output,
            "_PIPELINED" if is_pipelined else "",
        )
    )


def compare_with_linear_array(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    is_pipelined: bool,
) -> None:
    rng = np.random.default_rng(size_input * size_output + num_mult)
    frac_bits = bitwidth // 2
    weights, bias = random_parameters(rng, bitwidth, size_input, size_output)
    data_in = random_data(rng, bitwidth, size_input)

    build_dir = cocotb_test_fixture.get_artifact_dir().resolve() / "verilog"
    build_designs(
        build_dir,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        frac_bits,
        weights,
        bias,
        is_pipelined,
    )

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "expected_in": model_linear(weights, bias, data_in, bitwidth, frac_bits),
            "is_pipelined": is_pipelined,
        }
    )
    cocotb_test_fixture.set_top_module_name(TOP_COMPARE)
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, size_input, size_output, num_mult", SIZES)
def test_same_results_as_linear_array(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    compare_with_linear_array(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        is_pipelined=False,
    )


@pytest.mark.parametrize("num_mult", [1, 2])
def test_export_with_bram_flag(tmp_path, num_mult: int) -> None:
    layer = Linear(in_features=4, out_features=3, total_bits=8, frac_bits=4)
    layer.create_design("fc").save_to(
        tmp_path, take_vhdl=False, num_mult=num_mult, use_bram=True
    )

    assert sorted(file.name for file in tmp_path.iterdir()) == [
        "bram_dual.v",
        "fc_params.mem",
        "linear_bram_fc.v",
        "mac_bram.v",
        "mac_core.v",
        "mult_dsp_signed.v",
    ]
    words = build_parameter_memory(
        *layer.get_params_quant(), bitwidth=8, num_mult=num_mult
    )
    lines = (tmp_path / "fc_params.mem").read_text().split()
    assert [int(line, 16) for line in lines] == words
    code = (tmp_path / "linear_bram_fc.v").read_text()
    assert '"fc_params.mem"' in code
    assert tmp_path.resolve().as_posix() not in code


def test_bram_flag_needs_the_verilog_export(tmp_path) -> None:
    layer = Linear(in_features=4, out_features=3, total_bits=8, frac_bits=4)
    with pytest.raises(ValueError, match="take_vhdl=False"):
        layer.create_design("fc").save_to(tmp_path, use_bram=True)


@pytest.mark.parametrize(
    "num_mult, expected",
    [
        (1, [0xFC, 0x03, 0xFA, 0x02, 0x01, 0x05]),
        (2, [0xFC, 0x03, 0xFA, 0x00, 0x02, 0x01, 0x05, 0x00]),
    ],
)
def test_parameter_memory_ordering(num_mult: int, expected: list[int]) -> None:
    words = build_parameter_memory(
        weights=[[1, 2], [3, -4]], bias=[5, -6], bitwidth=8, num_mult=num_mult
    )
    assert words == expected


@pytest.mark.parametrize(
    "weights, bias, message",
    [
        ([[128, 0]], [0], "does not fit"),
        ([[1, 2], [3, 4]], [0], "one entry per neuron"),
    ],
)
def test_invalid_parameters_are_rejected(
    weights: list[list[int]], bias: list[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_parameter_memory(weights, bias=bias, bitwidth=8, num_mult=1)


@pytest.mark.parametrize("type_name", ["linear_bram", "linear_bram_pipelined"])
def test_more_than_two_multipliers_are_rejected(tmp_path, type_name: str) -> None:
    with pytest.raises(ValueError, match="NUM_MULT 1 or 2"):
        load_and_plugin(
            type=type_name,
            id="0",
            params={
                "BITWIDTH": 8,
                "NUM_MULT": 4,
                "SIZE_INPUT": 4,
                "SIZE_OUTPUT": 2,
                "BITS_SCALE_BIAS": 0,
                "BITS_SCALE_DOUT": 0,
            },
            packages=["linear"],
            path2save=tmp_path,
        )


def test_mem_file_uses_twos_complement(tmp_path) -> None:
    write_mem_file(path=tmp_path / "values.mem", data=[-1, -128, 127, 5], bitwidth=8)
    assert (tmp_path / "values.mem").read_text().split() == ["ff", "80", "7f", "05"]
