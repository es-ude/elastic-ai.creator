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


def reconstruct_results(bitwidth: int, result: LogicArray) -> list[int]:
    return [
        LogicArray(str(result)[i : i + bitwidth]).to_signed()
        for i in range(0, len(result), bitwidth)
    ]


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
    dut.DATA_IN.value = 0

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
    assert dut.DATA_VALID.value == 1
    if expected_in:
        expected = expected_in
    else:
        expected = model_linear_layer(
            bitwidth=bitwidth,
            bias=dut.BIAS.value,
            weights=dut.WEIGHTS.value,
            data=data_in,
        )
    for data_batch, expected_batch in zip(data_in, expected):
        dut.DO_CALC.value = 1
        dut.DATA_IN.value = LogicArray(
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
        assert num_clocks == size_input * size_output // num_mult + 2
        if not all_within_tolerance(result=result, expected=expected_batch, tol=0):
            print(f"data: {data_batch}")
            print(f"bias: {dut.BIAS.value}")
            print(f"weights: {dut.WEIGHTS.value}")
            print(f"result: {result}")
            print(f"expected: {expected_batch}")
            assert False
    await ClockCycles(dut.CLK_SYS, 4)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 3, 1),
        (8, 4, 3, 2),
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
            "expected_in": [[4, -1, -6], [-15, -12, -9], [10, 5, 0]],
        }
    )
    cocotb_test_fixture.set_top_module_name("LINEAR_ARRAY")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(linear, "verilog/linear_array.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_array.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.run(
        params={
            "BITWIDTH": bitwidth,
            "NUM_MULT": num_mult,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
            "BITS_SCALE_BIAS": 0,
        },
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 2, 1),
        (8, 6, 3, 1),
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
        "mac_array.v",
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
    cocotb_test_fixture.set_top_module_name("LINEAR_ARRAY_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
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
    dut.create_design(name="1").save_to(build_dir, take_vhdl=False, num_mult=num_mult)  # type: ignore
    cocotb_test_fixture.write(
        {
            "data_in": data_in_int,
            "expected_in": expected_out.int().tolist(),
        }
    )
    cocotb_test_fixture.set_top_module_name("LINEAR_ARRAY_1")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(
        params={},
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 1, 1),  # a single neuron
        (8, 4, 1, 4),
        (8, 4, 2, 1),  # accumulator limits
        (8, 16, 3, 4),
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
    cocotb_test_fixture.set_top_module_name("LINEAR_ARRAY_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult, weight_limit",
    [
        (8, 16, 3, 1, 4),  # no extra bits needed
        (12, 16, 3, 1, 4),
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
    cocotb_test_fixture.set_top_module_name("LINEAR_ARRAY_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.parametrize(
    "extra_params, expected",
    [
        ({}, "$clog2(SIZE_INPUT + 1)"),
        ({"BITS_OVERSIZE": 1}, "1"),
    ],
)
def test_bits_oversize_is_written_into_the_module(
    tmp_path, extra_params: dict[str, int], expected: str
) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    load_and_plugin(
        type="linear_array",
        id="0",
        params={
            "BITWIDTH": 8,
            "NUM_MULT": 1,
            "SIZE_INPUT": 4,
            "SIZE_OUTPUT": 2,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "WEIGHTS": "{8'sd1}",
            "BIAS": "{8'sd1}",
        }
        | extra_params,
        packages=["linear"],
        path2save=tmp_path,
    )

    code = (tmp_path / "linear_array_0.v").read_text()
    assert f"localparam integer BITS_OVERSIZE = {expected};\n" in code
    assert ".BITS_OVERSIZE(BITS_OVERSIZE)" in code


def test_design_export_estimates_bits_oversize(tmp_path) -> None:
    layer = Linear(in_features=6, out_features=2, total_bits=8, frac_bits=4)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[1] = 127 / 16
        layer.bias.zero_()

    layer.create_design("net").save_to(tmp_path, take_vhdl=False)

    code = (tmp_path / "linear_array_net.v").read_text()
    # 18 bits are enough for 6 * 127 * 128, the worst case would use 3 extra bits
    assert "localparam integer BITS_OVERSIZE = 2;\n" in code


@pytest.mark.parametrize("type_name", ["linear_array", "linear_array_pipelined"])
@pytest.mark.parametrize("num_mult", [0, 3, 8])
def test_invalid_num_mult_is_rejected(tmp_path, type_name: str, num_mult: int) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    with pytest.raises(ValueError, match="divisible by NUM_MULT"):
        load_and_plugin(
            type=type_name,
            id="0",
            params={
                "BITWIDTH": 8,
                "NUM_MULT": num_mult,
                "SIZE_INPUT": 4,
                "SIZE_OUTPUT": 2,
                "BITS_SCALE_BIAS": 0,
                "BITS_SCALE_DOUT": 0,
                "WEIGHTS": "{8'sd1}",
                "BIAS": "{8'sd1}",
            },
            packages=["linear"],
            path2save=tmp_path,
        )
