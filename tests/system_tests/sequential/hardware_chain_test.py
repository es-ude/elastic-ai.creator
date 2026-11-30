import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

import cocotb
import numpy as np
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from cocotb.types import LogicArray

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn import Sequential
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point import (
    HardSigmoid,
    HardTanh,
    Linear,
    PReLU,
    ReLU,
    Sigmoid,
)
from elasticai.creator.testing import CocotbTestFixture, eai_testbench

BITWIDTH = 8
NUM_SAMPLES = 6


def pack(values: list[int], bitwidth: int) -> int:
    """The first value of the software layer is in the highest bits."""
    word = 0
    for value in values:
        word = (word << bitwidth) | (value & ((1 << bitwidth) - 1))
    return word


def unpack(word: LogicArray, bitwidth: int) -> list[int]:
    bits = str(word)
    return [
        LogicArray(bits[i : i + bitwidth]).to_signed()
        for i in range(0, len(bits), bitwidth)
    ]


async def wait_for_data_valid(dut, level: int, max_cycles: int) -> None:
    for _ in range(max_cycles):
        await FallingEdge(dut.CLK_SYS)
        if dut.DATA_VALID.value == level:
            return
    raise AssertionError(f"DATA_VALID did not become {level}")


@cocotb.test()
@eai_testbench
async def hardware_chain_tb(
    dut,
    data_in: list[list[int]],
    expected: list[list[int]],
    max_cycles: int,
    **_: object,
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

    for sample, reference in zip(data_in, expected, strict=True):
        dut.DATA_IN.value = pack(sample, BITWIDTH)
        dut.DO_CALC.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        dut.DO_CALC.value = 0

        await wait_for_data_valid(dut, 0, max_cycles)
        await wait_for_data_valid(dut, 1, max_cycles)
        assert unpack(dut.DATA_OUT.value, BITWIDTH) == reference, f"input: {sample}"

        for _cycle in range(max_cycles):
            await FallingEdge(dut.CLK_SYS)
            assert dut.DATA_VALID.value == 1
        assert unpack(dut.DATA_OUT.value, BITWIDTH) == reference, f"input: {sample}"


def create_activation(name: str, frac_bits: int) -> DesignCreatorModule:
    match name:
        case "relu":
            return ReLU(total_bits=BITWIDTH)
        case "hardtanh":
            return HardTanh(total_bits=BITWIDTH, frac_bits=frac_bits)
        case "hardsigmoid":
            return HardSigmoid(total_bits=BITWIDTH, frac_bits=frac_bits)
        case "prelu":
            return PReLU(total_bits=BITWIDTH, frac_bits=frac_bits)
        case "sigmoid":
            return Sigmoid(total_bits=BITWIDTH, frac_bits=frac_bits, num_steps=16)
    raise ValueError(f"Unknown activation function {name}")


def create_linear(
    in_features: int,
    out_features: int,
    fxp: FxpArithmetic,
    weight_range: float,
    rng: np.random.Generator,
) -> Linear:
    layer = Linear(
        in_features=in_features,
        out_features=out_features,
        total_bits=fxp.total_bits,
        frac_bits=fxp.frac_bits,
    )
    limit = fxp.cut_as_integer(weight_range)
    for name, shape in (
        ("weight", (out_features, in_features)),
        ("bias", (out_features,)),
    ):
        values = rng.integers(-limit, limit + 1, size=shape)
        parameter = torch.nn.Parameter(
            fxp.as_rational(torch.tensor(values, dtype=torch.float32))
        )
        setattr(layer, name, parameter)
    return layer


def create_model(
    sizes: tuple[int, ...],
    activation: str,
    ends_with_activation: bool,
    fxp: FxpArithmetic,
    rng: np.random.Generator,
) -> Sequential:
    weight_range = 2.0 if activation == "sigmoid" else 0.5
    layers: list[DesignCreatorModule] = []
    for in_features, out_features in pairwise(sizes):
        linear = create_linear(in_features, out_features, fxp, weight_range, rng)
        layers.append(linear)
        layers.append(create_activation(activation, fxp.frac_bits))
    return Sequential(*(layers if ends_with_activation else layers[:-1]))


def build_chain_top(build_dir: Path, model: Sequential) -> str:
    """Connects the modules which the Sequential has written into build_dir."""
    counters: Counter[str] = Counter()
    wires: list[str] = []
    instances: list[str] = []
    size_input = size = model[0].in_features
    data, valid = "DATA_IN", "DO_CALC"

    for index, layer in enumerate(model):
        kind = type(layer).__name__.lower()
        [source] = (build_dir / f"{kind}_{counters[kind]}").glob("*.v")
        counters[kind] += 1
        [module] = re.findall(r"^\s*module\s+(\w+)", source.read_text(), re.MULTILINE)

        if isinstance(layer, Linear):
            size = layer.out_features
            wires.append(f"    wire valid_{index};")
            instances.append(
                f"    {module} L{index} (\n"
                "        .CLK_SYS(CLK_SYS),\n"
                "        .RSTN(RSTN),\n"
                "        .EN(EN),\n"
                f"        .DO_CALC({valid}),\n"
                "        .MOD_RDY(),\n"
                f"        .DATA_IN({data}),\n"
                f"        .DATA_OUT(data_{index}),\n"
                f"        .DATA_VALID(valid_{index})\n"
                "    );"
            )
            valid = f"valid_{index}"
        else:
            instances.append(
                f"    {module} #(.NUM_INPUTS({size})) A{index} "
                f"(.A({data}), .Q(data_{index}));"
            )
        wires.append(f"    wire signed [{size * BITWIDTH - 1}:0] data_{index};")
        data = f"data_{index}"

    return "\n".join(
        [
            "module CHAIN(",
            "    input wire CLK_SYS,",
            "    input wire RSTN,",
            "    input wire EN,",
            "    input wire DO_CALC,",
            f"    input wire signed [{size_input * BITWIDTH - 1}:0] DATA_IN,",
            f"    output wire signed [{size * BITWIDTH - 1}:0] DATA_OUT,",
            "    output wire DATA_VALID",
            ");",
            *wires,
            *instances,
            f"    assign DATA_OUT = {data};",
            f"    assign DATA_VALID = {valid};",
            "endmodule",
            "",
        ]
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "sizes, ends_with_activation",
    [
        ((6, 4, 2), False),
        ((8, 6, 5, 3), True),
    ],
)
@pytest.mark.parametrize(
    "activation, frac_bits",
    [
        ("relu", 4),
        ("hardtanh", 4),
        ("hardsigmoid", 4),
        ("prelu", 5),
        ("sigmoid", 5),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    sizes: tuple[int, ...],
    ends_with_activation: bool,
    activation: str,
    frac_bits: int,
) -> None:
    fxp = FxpArithmetic(
        FxpParams(total_bits=BITWIDTH, frac_bits=frac_bits, signed=True)
    )
    rng = np.random.default_rng(sum(sizes) + frac_bits)
    model = create_model(sizes, activation, ends_with_activation, fxp, rng)

    data_in = rng.integers(
        fxp.minimum_as_integer,
        fxp.maximum_as_integer + 1,
        size=(NUM_SAMPLES, sizes[0]),
    ).tolist()
    model.eval()
    with torch.no_grad():
        output = model(fxp.as_rational(torch.tensor(data_in, dtype=torch.float32)))
    expected = fxp.cut_as_integer(output).int().tolist()
    assert len({tuple(row) for row in expected}) > 1

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    model.create_design("my_network").save_to(build_dir, take_vhdl=False)  # type: ignore
    (build_dir / "chain.v").write_text(build_chain_top(build_dir, model))

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "expected": expected,
            "max_cycles": 2 * sum((a + 2) * b + 4 for a, b in pairwise(sizes)),
        }
    )
    cocotb_test_fixture.set_top_module_name("CHAIN")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/**/*.v")
    cocotb_test_fixture.run(params={}, defines={})
