from importlib.resources import files
from pathlib import Path

import cocotb
import numpy as np
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from cocotb.types import LogicArray

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams, int_converter
from elasticai.creator.nn.fixed_point.linear import Linear
from elasticai.creator.testing import (
    CocotbTestFixture,
    all_within_tolerance,
    eai_testbench,
)
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import linear, mac, multipliers


def model_linear_layer(
    bitwidth: int, bias: LogicArray, weights: LogicArray, data: list[list[int]]
) -> list[list[int]]:
    params = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    bias0 = [
        LogicArray(str(bias)[i : i + bitwidth]).to_signed()
        for i in range(0, len(bias), bitwidth)
    ]
    num_neurons = len(bias0)
    wght0 = [
        LogicArray(str(weights)[i : i + bitwidth]).to_signed()
        for i in range(0, len(weights), bitwidth)
    ]
    num_weights = int(len(wght0) / num_neurons)
    wght1 = [
        wght0[idx * num_weights : (idx + 1) * num_weights] for idx in range(num_neurons)
    ]

    sum = list()
    for vdata in data:
        psum = list()
        for vbias, vwghts in zip(bias0, wght1):
            vsum = vbias
            for val, wght in zip(vdata, vwghts):
                vsum += val * wght
            psum.append(vsum)
        data_clipped = np.clip(
            np.asarray(psum),
            a_min=params.minimum_as_integer,
            a_max=params.maximum_as_integer,
        ).tolist()
        sum.append(data_clipped)
    return sum


def rom_values(rom, bitwidth: int) -> list[str]:
    """Values of a LUTROM_SINGLE as binary strings, the first value first."""
    bits = str(rom.LUTROM_DATA.value)
    num_values = len(bits) // bitwidth
    return [
        bits[(num_values - 1 - idx) * bitwidth : (num_values - idx) * bitwidth]
        for idx in range(num_values)
    ]


def read_param_rom(
    dut, bitwidth: int, size_input: int, size_output: int, num_mult: int
) -> tuple[LogicArray, LogicArray]:
    """Bias from BIAS_ROM and weights from WEIGHT_ROM (neuron after neuron, no gaps).

    num_mult is not needed, the weights are read word-wise by the layer only.
    """
    weights = rom_values(dut.dut.WEIGHT_ROM, bitwidth)[: size_input * size_output]
    bias = rom_values(dut.dut.BIAS_ROM, bitwidth)[:size_output]
    return LogicArray("".join(reversed(bias))), LogicArray("".join(reversed(weights)))


def reconstruct_results(bitwidth: int, result: LogicArray) -> list[int]:
    return [
        LogicArray(str(result)[i : i + bitwidth]).to_signed()
        for i in range(0, len(result), bitwidth)
    ]


def get_latency(size_input: int, size_output: int, num_mult: int) -> int:
    """Clock cycles of one run, also used by the hardware test"""
    return size_input * size_output // num_mult + 2


@cocotb.test()
@eai_testbench
async def linear_tb(
    dut,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    data_in: list[list[int]],
    expected_in: list[list[int]],
    weight_limit: int = 0,  # only needed by the pytest side
):
    period_clk = 2
    conv = int_converter(total_bits=bitwidth, signed=True)

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
    dut.VEC_IN.value = 0

    # Start clock and make reset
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
    assert dut.DATA_VALID.value == 0, "no valid result before the first run"
    dut.DO_CALC.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.DO_CALC.value = 0
    while dut.DATA_VALID.value != 1:
        await FallingEdge(dut.CLK_SYS)
    await ClockCycles(dut.CLK_SYS, 2)
    bias, weights = read_param_rom(dut, bitwidth, size_input, size_output, num_mult)
    if expected_in:
        expected = expected_in
    else:
        expected = model_linear_layer(
            bitwidth=bitwidth,
            bias=bias,
            weights=weights,
            data=data_in,
        )
    for data_batch, expected_batch in zip(data_in, expected):
        dut.DO_CALC.value = 1
        dut.VEC_IN.value = LogicArray(
            "".join(
                conv.integer_to_binary_string_verilog(d).split("b")[-1]
                for d in data_batch
            )
        )
        await ClockCycles(dut.CLK_SYS, 2)
        dut.DO_CALC.value = 0

        await FallingEdge(dut.DATA_VALID)
        # DATA_VALID is combinational and can glitch at the rising clock edge
        num_clocks = 0
        await FallingEdge(dut.CLK_SYS)
        while dut.DATA_VALID.value != 1:
            await FallingEdge(dut.CLK_SYS)
            num_clocks += 1
        await ClockCycles(dut.CLK_SYS, 2)
        result = reconstruct_results(bitwidth=bitwidth, result=dut.DATA_OUT.value)
        await ClockCycles(dut.CLK_SYS, 8)
        # Check results
        assert num_clocks == get_latency(size_input, size_output, num_mult)
        assert all_within_tolerance(result=result, expected=expected_batch, tol=0), (
            f"data {data_batch}, result {result}, expected {expected_batch}"
        )
    await ClockCycles(dut.CLK_SYS, 4)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 3, 1),
        (8, 4, 3, 4),
    ],
)
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:

    cocotb_test_fixture.write(
        {
            "data_in": [[4, 3, 2, 4], [3, 2, 4, 4], [2, 4, 4, 3], [4, 4, 3, 2]],
            "expected_in": [],
        }
    )
    from elasticai.creator_plugins.linear.utils import _load_and_plugin

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    conv = int_converter(total_bits=bitwidth, signed=True)
    for name, size, num_parallel, aligned in (
        ("weights", size_input * size_output, num_mult, 1),
        ("bias", size_output, 1, 0),
    ):
        _load_and_plugin(
            type="lutrom_single_port",
            id="",
            params={
                "BITWIDTH": bitwidth,
                "ROMWIDTH": size,
                "NUM_PARALLEL": num_parallel,
                "ALIGNED": aligned,
                "LUTROM_DATA": conv.integer_to_decimal_string_array_verilog(
                    [(idx % 7) - 3 for idx in range(size)]
                ),
            },
            packages=["bram"],
            path2save=build_dir,
            module_name=f"lutrom_{name}",
        )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(linear, "verilog/linear_array.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "LINEAR_ARRAY",
        files=[Path(str(files(linear))) / "verilog/linear_array.v"],
        parameters={
            "BITWIDTH": bitwidth,
            "NUM_MULT": num_mult,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
            "BITS_SCALE_BIAS": 0,
        },
    )
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 2, 1),
        (8, 8, 2, 2),
    ],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    fxp = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    conv = int_converter(total_bits=bitwidth, signed=True)
    load_and_plugin(
        type="linear_array",
        id="0",
        params={
            "BITWIDTH": bitwidth,
            "NUM_MULT": num_mult,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "WEIGHTS": conv.integer_to_decimal_string_array_verilog(
                np.random.randint(
                    low=fxp.minimum_as_integer,
                    high=fxp.maximum_as_integer,
                    size=size_input * size_output,
                ).tolist()
            ),
            "BIAS": conv.integer_to_decimal_string_array_verilog(
                np.random.randint(
                    low=fxp.minimum_as_integer,
                    high=fxp.maximum_as_integer,
                    size=size_output,
                ).tolist()
            ),
        },
        packages=["linear"],
        path2save=build_dir,
    )
    files_available = [file.name for file in build_dir.glob("*.v")]
    files_available.sort()
    assert files_available == [
        "linear_array_0.v",
        "lutrom_single_port_0_bias.v",
        "lutrom_single_port_0_weights.v",
        "mac_core.v",
        "mult_dsp_signed.v",
    ]

    cocotb_test_fixture.write(
        {
            "data_in": [
                np.random.randint(
                    low=fxp.minimum_as_integer,
                    high=fxp.maximum_as_integer,
                    size=size_input,
                ).tolist()
                for _ in range(4)
            ],
            "expected_in": [],
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "LINEAR_ARRAY_0")
    cocotb_test_fixture.run(
        params={},
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 2, 1),
        (12, 40, 8, 8),
        (16, 512, 64, 8),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:

    frac_width = int(np.random.randint(low=1, high=bitwidth, size=1)[0])
    fxp = FxpParams(total_bits=bitwidth, frac_bits=frac_width, signed=True)
    arith = FxpArithmetic(fxp_params=fxp)

    weights = torch.randn(size=(size_output, size_input)) * (
        arith.maximum_as_rational - arith.minimum_as_rational
    )
    weights = torch.clip(
        input=weights / weights.abs().sum(),
        min=fxp.minimum_as_rational,
        max=fxp.maximum_as_rational,
    )
    bias = torch.rand(size=(size_output,)) * (
        arith.maximum_as_rational - arith.minimum_as_rational
    )
    bias = torch.clip(
        input=bias / bias.abs().sum(),
        min=fxp.minimum_as_rational,
        max=fxp.maximum_as_rational,
    )

    dut = Linear(
        in_features=size_input,
        out_features=size_output,
        total_bits=bitwidth,
        frac_bits=frac_width,
    )
    dut.bias = torch.nn.Parameter(arith.round_to_rational(bias))
    dut.weight = torch.nn.Parameter(arith.round_to_rational(weights))
    data_in_int = [
        np.random.randint(
            low=fxp.minimum_as_integer,
            high=fxp.maximum_as_integer,
            size=size_input,
        ).tolist()
        for _ in range(8)
    ]
    data_in_fxp = torch.FloatTensor(data_in_int) * fxp.minimum_step_as_rational

    dut.eval()
    with torch.no_grad():
        expected_out = dut(data_in_fxp) / fxp.minimum_step_as_rational

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    dut.create_design(name="1").save_to(build_dir, take_vhdl=False, num_mult=num_mult)
    cocotb_test_fixture.write(
        {
            "data_in": data_in_int,
            "expected_in": expected_out.int().tolist(),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "LINEAR_ARRAY_1")
    cocotb_test_fixture.run(
        params={},
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 1, 1),  # a single neuron
        (8, 4, 2, 1),  # accumulator limits
    ],
)
def test_limits(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    conv = int_converter(total_bits=bitwidth, signed=True)
    minimum, maximum = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    frac_bits = bitwidth - 1
    # Neurons with the largest possible positive and negative sums, bias included
    extremes = [minimum, maximum, minimum][:size_output]

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="linear_array",
        id="0",
        params={
            "BITWIDTH": bitwidth,
            "NUM_MULT": num_mult,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
            "BITS_SCALE_BIAS": frac_bits,
            "BITS_SCALE_DOUT": frac_bits,
            "WEIGHTS": conv.integer_to_decimal_string_array_verilog(
                [value for value in extremes for _ in range(size_input)]
            ),
            "BIAS": conv.integer_to_decimal_string_array_verilog(extremes),
        },
        packages=["linear"],
        path2save=build_dir,
    )

    data_in = [
        [maximum] * size_input,
        [minimum] * size_input,
        [(maximum, minimum)[i % 2] for i in range(size_input)],
        [i + 1 for i in range(size_input)],
    ]
    expected = [
        [
            max(
                minimum,
                min(
                    maximum,
                    ((value << frac_bits) + value * sum(data) + (1 << (frac_bits - 1)))
                    >> frac_bits,
                ),
            )
            for value in extremes
        ]
        for data in data_in
    ]
    cocotb_test_fixture.write({"data_in": data_in, "expected_in": expected})
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "LINEAR_ARRAY_0")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult, weight_limit",
    [
        (8, 16, 3, 1, 4),  # no extra bits needed
        (8, 16, 3, 4, 40),
        (8, 8, 2, 2, 127),
    ],
)
def test_estimated_bits_oversize(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
    weight_limit: int,
) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin
    from elasticai.creator_plugins.mac.utils import estimate_bits_oversize

    conv = int_converter(total_bits=bitwidth, signed=True)
    minimum, maximum = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    frac_bits = bitwidth - 1
    rng = np.random.default_rng(weight_limit)
    weights = rng.integers(
        -weight_limit, weight_limit + 1, size=(size_output, size_input)
    ).tolist()
    bias = rng.integers(minimum, maximum + 1, size=size_output).tolist()
    bits_oversize = estimate_bits_oversize(
        weights,
        bias,
        bitwidth=bitwidth,
        bits_scale_bias=frac_bits,
        bits_scale_dout=frac_bits,
    )
    assert bits_oversize < size_input.bit_length()

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="linear_array",
        id="0",
        params={
            "BITWIDTH": bitwidth,
            "NUM_MULT": num_mult,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
            "BITS_SCALE_BIAS": frac_bits,
            "BITS_SCALE_DOUT": frac_bits,
            "BITS_OVERSIZE": bits_oversize,
            "WEIGHTS": conv.integer_to_decimal_string_array_verilog(
                [value for row in weights for value in row]
            ),
            "BIAS": conv.integer_to_decimal_string_array_verilog(bias),
        },
        packages=["linear"],
        path2save=build_dir,
    )

    # For each neuron the inputs giving its largest and its smallest sum
    data_in = [
        [high if weight > 0 else low for weight in row]
        for row in weights
        for high, low in ((maximum, minimum), (minimum, maximum))
    ]
    data_in += rng.integers(minimum, maximum + 1, size=(2, size_input)).tolist()
    expected = [
        [
            max(
                minimum,
                min(
                    maximum,
                    (
                        (offset << frac_bits)
                        + sum(w * x for w, x in zip(row, data))
                        + (1 << (frac_bits - 1))
                    )
                    >> frac_bits,
                ),
            )
            for row, offset in zip(weights, bias)
        ]
        for data in data_in
    ]
    cocotb_test_fixture.write({"data_in": data_in, "expected_in": expected})
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "LINEAR_ARRAY_0")
    cocotb_test_fixture.run(params={}, defines={})
