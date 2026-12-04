import re
from collections import Counter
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
    ArgMax,
    AvgPooling1d,
    Conv1d,
    Flatten1d,
    HardSigmoid,
    HardTanh,
    Linear,
    MaxPooling1d,
    PReLU,
    ReLU,
    Sigmoid,
)
from elasticai.creator.testing import CocotbTestFixture, eai_testbench

BITWIDTH = 8
NUM_SAMPLES = 12
INPUT_SHAPE = (2, 11)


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
    logits: list[list[int]],
    expected: list[int],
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

    for sample, reference, index in zip(data_in, logits, expected, strict=True):
        dut.DATA_IN.value = pack(sample, BITWIDTH)
        dut.DO_CALC.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        dut.DO_CALC.value = 0

        await wait_for_data_valid(dut, 0, max_cycles)
        await wait_for_data_valid(dut, 1, max_cycles)
        assert unpack(dut.LOGITS.value, BITWIDTH) == reference, f"input: {sample}"
        assert dut.DATA_OUT.value.to_unsigned() == index, f"input: {sample}"

        for _cycle in range(max_cycles):
            await FallingEdge(dut.CLK_SYS)
            assert dut.DATA_VALID.value == 1
        assert unpack(dut.LOGITS.value, BITWIDTH) == reference, f"input: {sample}"
        assert dut.DATA_OUT.value.to_unsigned() == index, f"input: {sample}"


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


def set_random_parameters(
    layer: Linear | Conv1d,
    fxp: FxpArithmetic,
    weight_range: float,
    rng: np.random.Generator,
) -> None:
    limit = fxp.cut_as_integer(weight_range)
    for name in ("weight", "bias"):
        shape = tuple(getattr(layer, name).shape)
        values = rng.integers(-limit, limit + 1, size=shape)
        parameter = torch.nn.Parameter(
            fxp.as_rational(torch.tensor(values, dtype=torch.float32))
        )
        setattr(layer, name, parameter)


def create_model(
    activation: str, fxp: FxpArithmetic, rng: np.random.Generator
) -> Sequential:
    weight_range = 2.0 if activation == "sigmoid" else 0.5

    def conv1d(
        in_channels: int, out_channels: int, signal_length: int, kernel_size: int
    ) -> Conv1d:
        layer = Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            signal_length=signal_length,
            kernel_size=kernel_size,
            total_bits=fxp.total_bits,
            frac_bits=fxp.frac_bits,
        )
        set_random_parameters(layer, fxp, weight_range, rng)
        return layer

    def linear(in_features: int, out_features: int) -> Linear:
        layer = Linear(
            in_features=in_features,
            out_features=out_features,
            total_bits=fxp.total_bits,
            frac_bits=fxp.frac_bits,
        )
        set_random_parameters(layer, fxp, weight_range, rng)
        return layer

    return Sequential(
        conv1d(INPUT_SHAPE[0], 3, INPUT_SHAPE[1], 3),
        create_activation(activation, fxp.frac_bits),
        MaxPooling1d(
            total_bits=fxp.total_bits, in_features=9, kernel_size=2, num_channels=3
        ),
        conv1d(3, 4, 4, 2),
        create_activation(activation, fxp.frac_bits),
        AvgPooling1d(
            total_bits=fxp.total_bits,
            frac_bits=fxp.frac_bits,
            in_features=3,
            num_channels=4,
        ),
        Flatten1d(total_bits=fxp.total_bits, in_features=1, num_channels=4),
        linear(4, 5),
        create_activation(activation, fxp.frac_bits),
        linear(5, 3),
        ArgMax(total_bits=fxp.total_bits, in_features=3),
    )


def output_sizes(model: Sequential) -> list[int]:
    """Number of output values of each layer for one sample."""
    sizes = []
    x = torch.zeros(1, *INPUT_SHAPE)
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            sizes.append(x[0].numel())
    return sizes


def estimate_cycles(model: Sequential) -> int:
    cycles = 0
    for layer, size in zip(model, output_sizes(model), strict=True):
        if isinstance(layer, Linear):
            cycles += (layer.in_features + 2) * layer.out_features + 4
        elif isinstance(layer, Conv1d):
            cycles += size * (layer.in_channels * layer.kernel_size[0] + 2) + 4
    return cycles


def build_chain_top(build_dir: Path, model: Sequential) -> str:
    """Connects the modules which the Sequential has written into build_dir.

    The last layer has to be ArgMax. LOGITS are its input values.
    """
    counters: Counter[str] = Counter()
    wires: list[str] = []
    instances: list[str] = []
    clocked: list[int] = []
    size_input = size = int(np.prod(INPUT_SHAPE))
    sizes = output_sizes(model)
    data, valid = "DATA_IN", "DO_CALC"

    for index, layer in enumerate(model):
        kind = type(layer).__name__.lower()
        [source] = [
            file
            for file in (build_dir / f"{kind}_{counters[kind]}").glob("*.v")
            if not file.name.startswith("lutrom_")
        ]
        counters[kind] += 1
        [module] = re.findall(r"^\s*module\s+(\w+)", source.read_text(), re.MULTILINE)

        if isinstance(layer, (Linear, Conv1d)):
            wires.append(f"    wire valid_{index}, rdy_{index}, next_rdy_{index};")
            clocked.append(index)
            instances.append(
                f"    {module} L{index} (\n"
                "        .CLK_SYS(CLK_SYS),\n"
                "        .RSTN(RSTN),\n"
                "        .EN(EN),\n"
                f"        .DO_CALC({valid}),\n"
                f"        .MOD_RDY(rdy_{index}),\n"
                f"        .NEXT_RDY(next_rdy_{index}),\n"
                f"        .DATA_IN({data}),\n"
                f"        .DATA_OUT(data_{index}),\n"
                f"        .DATA_VALID(valid_{index})\n"
                "    );"
            )
            valid = f"valid_{index}"
        elif isinstance(layer, (MaxPooling1d, AvgPooling1d, Flatten1d, ArgMax)):
            instances.append(f"    {module} A{index} (.A({data}), .Q(data_{index}));")
        else:
            instances.append(
                f"    {module} #(.NUM_INPUTS({size})) A{index} "
                f"(.A({data}), .Q(data_{index}));"
            )
        logits, logits_width = data, size * BITWIDTH
        size = sizes[index]
        width = (
            layer.create_design("argmax").index_bits
            if isinstance(layer, ArgMax)
            else size * BITWIDTH
        )
        wires.append(f"    wire signed [{width - 1}:0] data_{index};")
        data = f"data_{index}"

    ready = [f"rdy_{index}" for index in clocked[1:]] + ["1'b1"]
    for index, next_ready in zip(clocked, ready):
        instances.append(f"    assign next_rdy_{index} = {next_ready};")

    return "\n".join(
        [
            "module CHAIN(",
            "    input wire CLK_SYS,",
            "    input wire RSTN,",
            "    input wire EN,",
            "    input wire DO_CALC,",
            f"    input wire signed [{size_input * BITWIDTH - 1}:0] DATA_IN,",
            f"    output wire [{width - 1}:0] DATA_OUT,",
            f"    output wire signed [{logits_width - 1}:0] LOGITS,",
            "    output wire DATA_VALID",
            ");",
            *wires,
            *instances,
            f"    assign DATA_OUT = {data};",
            f"    assign LOGITS = {logits};",
            f"    assign DATA_VALID = {valid};",
            "endmodule",
            "",
        ]
    )


@pytest.mark.simulation
@pytest.mark.parametrize("activation, frac_bits", [("prelu", 5)])
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    activation: str,
    frac_bits: int,
) -> None:
    fxp = FxpArithmetic(
        FxpParams(total_bits=BITWIDTH, frac_bits=frac_bits, signed=True)
    )
    rng = np.random.default_rng(frac_bits)
    model = create_model(activation, fxp, rng)

    data_in = rng.integers(
        fxp.minimum_as_integer,
        fxp.maximum_as_integer + 1,
        size=(NUM_SAMPLES, int(np.prod(INPUT_SHAPE))),
    ).tolist()
    model.eval()
    inputs = fxp.as_rational(
        torch.tensor(data_in, dtype=torch.float32).view(-1, *INPUT_SHAPE)
    )
    with torch.no_grad():
        output = inputs
        for layer in list(model)[:-1]:
            output = layer(output)
        expected = model(inputs).tolist()
    logits = fxp.cut_as_integer(output).int().tolist()
    assert len(set(expected)) > 1

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    model.create_design("my_network").save_to(build_dir, take_vhdl=False)  # type: ignore
    (build_dir / "chain.v").write_text(build_chain_top(build_dir, model))

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "logits": logits,
            "expected": expected,
            "max_cycles": 2 * estimate_cycles(model),
        }
    )
    cocotb_test_fixture.set_top_module_name("CHAIN")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/**/*.v")
    cocotb_test_fixture.run(params={}, defines={})
