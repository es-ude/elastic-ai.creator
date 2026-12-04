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
    logits_signal: str,
    expected: list[int],
    max_cycles: int,
    **_: object,
):
    logits_wire = getattr(dut, logits_signal)
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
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
        assert unpack(logits_wire.value, BITWIDTH) == reference, f"input: {sample}"
        assert dut.DATA_OUT.value.to_unsigned() == index, f"input: {sample}"

        for _cycle in range(max_cycles):
            await FallingEdge(dut.CLK_SYS)
            assert dut.DATA_VALID.value == 1
        assert unpack(logits_wire.value, BITWIDTH) == reference, f"input: {sample}"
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
    activation: str,
    fxp: FxpArithmetic,
    rng: np.random.Generator,
    classifier: str = "linear",
) -> Sequential:
    """Network with two convolutions, pooling and a classifier before the ArgMax.

    The classifier is either an average pooling, a flatten layer and two linear
    layers, or a flatten layer directly after the second convolution and one
    linear layer.
    """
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

    features = [
        conv1d(INPUT_SHAPE[0], 3, INPUT_SHAPE[1], 3),
        create_activation(activation, fxp.frac_bits),
        MaxPooling1d(
            total_bits=fxp.total_bits, in_features=9, kernel_size=2, num_channels=3
        ),
    ]
    if classifier == "flatten":
        return Sequential(
            *features,
            conv1d(3, 4, 4, 2),
            create_activation(activation, fxp.frac_bits),
            Flatten1d(total_bits=fxp.total_bits, in_features=3, num_channels=4),
            linear(12, 3),
            ArgMax(total_bits=fxp.total_bits, in_features=3),
        )
    return Sequential(
        *features,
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


def logits_signal(model: Sequential) -> str:
    """Wire in the top module which carries the input values of the ArgMax."""
    layers = list(model)
    assert isinstance(layers[-1], ArgMax)
    last = max(
        i for i, layer in enumerate(layers) if isinstance(layer, Linear | Conv1d)
    )
    kind = type(layers[last]).__name__.lower()
    count = sum(type(layer) is type(layers[last]) for layer in layers[:last])
    return f"i_{kind}_{count}_DATA_OUT"


@pytest.mark.simulation
@pytest.mark.parametrize(
    "activation, frac_bits, classifier",
    [("prelu", 5, "linear"), ("prelu", 5, "flatten")],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    activation: str,
    frac_bits: int,
    classifier: str,
) -> None:
    """The files which the Sequential writes, with the logits before the ArgMax."""
    fxp = FxpArithmetic(
        FxpParams(total_bits=BITWIDTH, frac_bits=frac_bits, signed=True)
    )
    rng = np.random.default_rng(frac_bits)
    model = create_model(activation, fxp, rng, classifier)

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

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "logits": logits,
            "logits_signal": logits_signal(model),
            "expected": expected,
            "max_cycles": 2 * estimate_cycles(model),
        }
    )
    cocotb_test_fixture.set_top_module_name("MY_NETWORK")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/**/*.v")
    cocotb_test_fixture.run(params={}, defines={})
