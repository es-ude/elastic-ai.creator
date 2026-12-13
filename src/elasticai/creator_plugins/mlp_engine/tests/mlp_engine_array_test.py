from collections.abc import Awaitable, Callable
from importlib.resources import files
from pathlib import Path
from typing import Any

import cocotb
import numpy as np
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge
from cocotb.types import LogicArray
from cocotb.utils import get_sim_time

from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear, ReLU
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import act_func, mac, mlp_engine, multipliers
from elasticai.creator_plugins.mlp_engine.model import (
    Autoencoder,
    sequential_parameters,
)
from elasticai.creator_plugins.mlp_engine.src.mlp_engine import (
    bias_values,
    computation_cycles,
    hardware_forward,
    num_params,
    tanh_steps,
    weight_values,
)
from elasticai.creator_plugins.mlp_engine.utils import (
    _concat,
    _load_and_plugin,
    load_and_plugin,
)

PERIOD_NS = 2


def pack(values: list[int], bitwidth: int) -> str:
    return "".join(format(v % 2**bitwidth, f"0{bitwidth}b") for v in values)


def unpack(bits: str, bitwidth: int) -> list[int]:
    return [
        LogicArray(bits[i : i + bitwidth]).to_signed()
        for i in range(0, len(bits), bitwidth)
    ]


def random_values(rng: np.random.Generator, bitwidth: int, size: int) -> list[int]:
    return rng.integers(-(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1), size).tolist()


@cocotb.test()
@eai_testbench
async def mlp_engine_array_tb(
    dut,
    bitwidth_in: int,
    bitwidth_out: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
    **_,
):
    await run_testbench(dut, bitwidth_in, bitwidth_out, data_in, expected, cycles)


async def run_testbench(
    dut,
    bitwidth_in: int,
    bitwidth_out: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
    setup: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Handshake, abort with EN and results of all inputs.

    DATA_VALID is low after the reset until the first run is complete. MOD_RDY
    falls together with the rising edge of DO_CALC, so the cycles of a run are
    counted from there: the DO_CALC which is set at a falling edge of the clock
    is one cycle ahead of the start of the run. NEXT_RDY low blocks a new run,
    while the result is kept. setup runs after the reset, while EN is still low.
    """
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
    if setup is not None:
        await setup()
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
    assert dut.MOD_RDY.value == 1

    await FallingEdge(dut.CLK_SYS)
    dut.VEC_IN.value = LogicArray(pack(data_in[0], bitwidth_in))
    dut.DO_CALC.value = 1
    await ClockCycles(dut.CLK_SYS, 5)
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
        await ReadOnly()
        assert dut.MOD_RDY.value == 0, f"not ready with the start, input: {data}"
        if not hold_do_calc:
            await FallingEdge(dut.CLK_SYS)
            dut.DO_CALC.value = 0

        await RisingEdge(dut.DATA_VALID)
        stop = get_sim_time(unit="ns")
        await ReadOnly()
        result_at_valid = unpack(str(dut.DATA_OUT.value), bitwidth_out)
        assert result_at_valid == reference_out, f"input: {data}"
        assert int(stop - start) // PERIOD_NS == cycles + 1, f"input: {data}"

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

    await FallingEdge(dut.CLK_SYS)
    dut.NEXT_RDY.value = 0
    dut.VEC_IN.value = LogicArray(pack(data_in[1], bitwidth_in))
    await ClockCycles(dut.CLK_SYS, 2)
    assert dut.MOD_RDY.value == 0, "not ready while the receiver is not ready"
    assert dut.DATA_VALID.value == 1, "the result is kept"
    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 1
    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 0
    for _cycle in range(cycles + 4):
        await ClockCycles(dut.CLK_SYS, 1)
        await ReadOnly()
        assert dut.DATA_VALID.value == 1, "no new run while NEXT_RDY is low"
        assert dut.MOD_RDY.value == 0
    assert unpack(str(dut.DATA_OUT.value), bitwidth_out) == expected[0]

    await FallingEdge(dut.CLK_SYS)
    dut.NEXT_RDY.value = 1
    await ClockCycles(dut.CLK_SYS, 1)
    await ReadOnly()
    assert dut.MOD_RDY.value == 1, "ready again with the receiver"
    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 1
    await FallingEdge(dut.CLK_SYS)
    dut.DO_CALC.value = 0
    await RisingEdge(dut.DATA_VALID)
    await ReadOnly()
    assert unpack(str(dut.DATA_OUT.value), bitwidth_out) == expected[1]


TEMPLATE_PARAMS: dict[str, Any] = {
    "BITWIDTH": 8,
    "FRAC_WIDTH": 5,
    "ACC_WIDTH": 16,
    "NUM_MULT": 4,
    "LAYER_DIMS": [6, 3],
    "PARAMS": list(range(8)) + [0] * 13,
    "LAYER_ACT": [False],
    "ACT": ([], [0]),
}


def write_testdata(
    fixture: CocotbTestFixture, params: dict, data: list[list[int]]
) -> None:
    fixture.write(
        {
            "bitwidth_in": params["BITWIDTH"],
            "bitwidth_out": params["BITWIDTH"],
            "data_in": data,
            "expected": [hardware_forward(params, d) for d in data],
            "cycles": computation_cycles(params["LAYER_DIMS"], params["NUM_MULT"]),
        }
    )


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with the parameters which mlp_engine_array.v contains.

    It has one layer, so the activation of the act_func template is not used. The
    template instantiates the modules LUTROM_WEIGHTS and LUTROM_BIAS, they are written
    here with the bias and the (padded) weights of TEMPLATE_PARAMS: 0, 1, ..., 7, then zeros.
    """
    rng = np.random.default_rng(0)
    data = [random_values(rng, 8, 6) for _ in range(4)]
    write_testdata(cocotb_test_fixture, TEMPLATE_PARAMS, data)
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(mlp_engine, "verilog/mlp_engine_array.v")
    cocotb_test_fixture.add_srcs_from_package(act_func, "verilog/precomputed_scalar.v")
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    dimensions, memory = TEMPLATE_PARAMS["LAYER_DIMS"], TEMPLATE_PARAMS["PARAMS"]
    for name, values, num_parallel, aligned in (
        (
            "weights",
            weight_values(dimensions, memory, TEMPLATE_PARAMS["NUM_MULT"]),
            TEMPLATE_PARAMS["NUM_MULT"],
            1,
        ),
        ("bias", bias_values(dimensions, memory), 1, 0),
    ):
        _load_and_plugin(
            type="lutrom_single_port",
            id="",
            params={
                "BITWIDTH": TEMPLATE_PARAMS["BITWIDTH"],
                "ROMWIDTH": len(values),
                "NUM_PARALLEL": num_parallel,
                "ALIGNED": aligned,
                "LUTROM_DATA": _concat(values, TEMPLATE_PARAMS["BITWIDTH"]),
            },
            packages=["bram"],
            path2save=build_dir,
            module_name=f"lutrom_{name}",
        )
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/lutrom_*.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "MLP_ENGINE_ARRAY",
        files=[Path(str(files(mlp_engine))) / "verilog/mlp_engine_array.v"],
    )
    cocotb_test_fixture.run(params={}, defines={})


def build_and_run(
    fixture: CocotbTestFixture,
    params: dict,
    data: list[list[int]],
    use_lut_mult: bool = False,
) -> None:
    build_dir = fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="mlp_engine_array",
        id="0",
        params=params,
        packages=["mlp_engine"],
        path2save=build_dir,
        use_lut_mult=use_lut_mult,
    )
    multiplier = "mult_lut_signed" if use_lut_mult else "mult_dsp_signed"
    adders = ["adder_full.v", "adder_half.v"] if use_lut_mult else []
    assert sorted(file.name for file in build_dir.glob("*.v")) == sorted(
        [
            f"{multiplier}.v",
            "lutrom_single_port_0_bias.v",
            "lutrom_single_port_0_weights.v",
            "mac_core.v",
            "precomputed_scalar_0_act.v",
            "mlp_engine_array_0.v",
        ]
        + adders
    )
    write_testdata(fixture, params, data)
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(fixture, "MLP_ENGINE_ARRAY_0")
    fixture.run(params={}, defines={})


@pytest.mark.simulation
def test_build(cocotb_test_fixture: CocotbTestFixture) -> None:
    """Three layers, activation also after the last one, the LUT multiplier."""
    dimensions = [7, 5, 6, 2]
    rng = np.random.default_rng(1)
    params = {
        "BITWIDTH": 6,
        "FRAC_WIDTH": 3,
        "ACC_WIDTH": 14,
        "NUM_MULT": 3,
        "LAYER_DIMS": dimensions,
        "PARAMS": random_values(rng, 4, num_params(dimensions)),
        "LAYER_ACT": [True, False, True],
        "ACT": tanh_steps(6, 3),
    }
    data = [random_values(rng, 6, dimensions[0]) for _ in range(5)]
    build_and_run(cocotb_test_fixture, params, data, use_lut_mult=True)


@pytest.mark.simulation
@pytest.mark.parametrize("acc_width", [16, 24])
def test_worst_case(cocotb_test_fixture: CocotbTestFixture, acc_width: int) -> None:
    """Largest products: the 16 bit accumulator wraps around as in the VHDL design."""
    dimensions = [8, 4, 2]
    memory = []
    for in_features, out_features in zip(dimensions[:-1], dimensions[1:]):
        values = [127 if neuron % 2 == 0 else -128 for neuron in range(out_features)]
        memory += values
        for value in values:
            memory += [value] * in_features
    params = {
        "BITWIDTH": 8,
        "FRAC_WIDTH": 5,
        "ACC_WIDTH": acc_width,
        "NUM_MULT": 4,
        "LAYER_DIMS": dimensions,
        "PARAMS": memory,
        "LAYER_ACT": [True, False],
        "ACT": tanh_steps(8, 5),
    }
    data = [[-128] * 8, [127] * 8, [0] * 8, [127, -128] * 4]
    build_and_run(cocotb_test_fixture, params, data)


def autoencoder_encoder() -> Sequential:
    return Autoencoder(dimensions=(8, 6, 4, 3)).encoder


def relu_network() -> Sequential:
    return Sequential(
        Linear(in_features=6, out_features=4, total_bits=8, frac_bits=4),
        ReLU(total_bits=8),
        Linear(in_features=4, out_features=3, total_bits=8, frac_bits=4),
        ReLU(total_bits=8),
    )


NETWORKS = {
    "autoencoder_encoder": autoencoder_encoder,
    "relu_network": relu_network,
}


@pytest.mark.simulation
@pytest.mark.parametrize(
    "network, num_mult",
    [("autoencoder_encoder", 3), ("relu_network", 2)],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture, network: str, num_mult: int
) -> None:
    """Parameters derived from a Sequential: a small encoder (8-6-4-3, tanh) and a
    network with ReLU after the last layer."""
    torch.manual_seed(2)
    sequential = NETWORKS[network]()
    with torch.no_grad():
        for parameter in sequential.parameters():
            parameter.uniform_(-1.0, 1.0)
    params = sequential_parameters(sequential, num_mult=num_mult)
    rng = np.random.default_rng(3)
    bits = params["BITWIDTH"]
    data = [random_values(rng, bits, params["LAYER_DIMS"][0]) for _ in range(4)]
    outputs = [hardware_forward(params, d) for d in data]
    assert len({v for row in outputs for v in row}) > 2
    build_and_run(cocotb_test_fixture, params, data)
