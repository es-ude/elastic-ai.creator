from importlib.resources import files
from pathlib import Path
from random import Random

import cocotb
import pytest
import torch
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from torch import tensor

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator.nn.fixed_point import AvgPooling1d, MaxPooling1d
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import pooling

MODES = ("maxpooling1d", "avgpooling1d")


def pack(values: list[int], bitwidth: int) -> int:
    """The first value is in the highest bits."""
    word = 0
    for value in values:
        word = (word << bitwidth) | (value & ((1 << bitwidth) - 1))
    return word


def unpack_signed(bus: int, num_values: int, bitwidth: int) -> list[int]:
    mask = (1 << bitwidth) - 1
    sign = 1 << (bitwidth - 1)
    values = [(bus >> (idx * bitwidth)) & mask for idx in reversed(range(num_values))]
    return [val - (1 << bitwidth) if val & sign else val for val in values]


def model_pooling(
    mode: str, sample: list[int], channels: int, kernel: int, stride: int
) -> list[int]:
    length = len(sample) // channels
    result = []
    for channel in range(channels):
        row = sample[channel * length : (channel + 1) * length]
        for start in range(0, length - kernel + 1, stride):
            window = row[start : start + kernel]
            result.append(
                max(window) if mode == "maxpooling1d" else sum(window) // kernel
            )
    return result


def build_stimuli(bitwidth: int, num_values: int) -> list[list[int]]:
    config = FxpParams(total_bits=bitwidth, frac_bits=0, signed=True)
    lower, upper = config.minimum_as_integer, config.maximum_as_integer
    rand = Random(1)
    stimuli = [[val] * num_values for val in (lower, -1, 0, upper)]
    for pos in range(num_values):
        single = [lower] * num_values
        single[pos] = upper
        stimuli.append(single)
    stimuli.extend(
        [[rand.randint(lower, upper) for _ in range(num_values)] for _ in range(100)]
    )
    return stimuli


@cocotb.test()
@eai_testbench
async def check_transfer_function(
    dut,
    bitwidth: int,
    cycles: int,
    stimuli: list,
    expected: list,
    **_,
):
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
    dut.VEC_IN.value = 0
    cocotb.start_soon(Clock(dut.CLK_SYS, 2, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)
    assert dut.DATA_VALID.value == 0, "no valid result before the first run"

    for sample, check in zip(stimuli, expected, strict=True):
        dut.VEC_IN.value = pack(sample, bitwidth)
        dut.DO_CALC.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        dut.DO_CALC.value = 0

        await FallingEdge(dut.CLK_SYS)
        num_clocks = 1
        while dut.DATA_VALID.value != 1 and num_clocks <= cycles + 8:
            await FallingEdge(dut.CLK_SYS)
            num_clocks += 1
        assert num_clocks == cycles, f"input: {sample}"
        result = unpack_signed(int(dut.DATA_OUT.value), len(check), bitwidth)
        assert result == check, f"input: {sample}"
        await ClockCycles(dut.CLK_SYS, 2)


def _run(
    fixture: CocotbTestFixture,
    mode: str,
    bitwidth: int,
    channels: int,
    length: int,
    kernel: int,
    stride: int,
    from_template: bool,
    module: str | None = None,
) -> None:
    stimuli = build_stimuli(bitwidth, channels * length)
    expected = [model_pooling(mode, s, channels, kernel, stride) for s in stimuli]
    windows = (length - kernel) // stride + 1
    fixture.write(
        {
            "bitwidth": bitwidth,
            "cycles": channels * windows * kernel,
            "stimuli": stimuli,
            "expected": expected,
        }
    )
    fixture.clear_srcs()
    if from_template:
        module = mode.upper()
        path = Path(str(files(pooling))) / f"verilog/{mode}.v"
        fixture.add_srcs_from_package(pooling, f"verilog/{mode}.v")
        add_vector_input_wrapper(
            fixture,
            module,
            files=[path],
            parameters={
                "BITWIDTH": bitwidth,
                "NUM_INPUTS": length,
                "NUM_CHANNELS": channels,
                "KERNEL_SIZE": kernel,
                "STRIDE": stride,
            },
        )
    else:
        assert module is not None
        fixture.add_srcs_from_artifact_dir("verilog/*.v")
        add_vector_input_wrapper(fixture, module)
    fixture.set_top_module_name(f"{module}_VECTOR_INPUT")
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "bitwidth, channels, length, kernel, stride",
    [
        (8, 3, 11, 4, 2),  # overlapping windows, the last value is ignored
        (6, 2, 10, 2, 3),  # gaps between the windows
        (8, 2, 7, 1, 1),  # window of one value
    ],
)
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    mode: str,
    bitwidth: int,
    channels: int,
    length: int,
    kernel: int,
    stride: int,
) -> None:
    _run(cocotb_test_fixture, mode, bitwidth, channels, length, kernel, stride, True)


@pytest.mark.simulation
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "total_bits, frac_bits, channels, length, kernel, stride",
    [(8, 4, 2, 9, 4, 2)],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    mode: str,
    total_bits: int,
    frac_bits: int,
    channels: int,
    length: int,
    kernel: int,
    stride: int,
) -> None:
    layer = (
        MaxPooling1d(total_bits=total_bits, kernel_size=kernel, stride=stride)
        if mode == "maxpooling1d"
        else AvgPooling1d(
            total_bits=total_bits,
            frac_bits=frac_bits,
            kernel_size=kernel,
            stride=stride,
        )
    )
    stimuli = build_stimuli(total_bits, channels * length)
    xin = (tensor(stimuli, dtype=torch.float64) * 2.0**-frac_bits).reshape(
        -1, channels, length
    )
    expected = [
        [round(value * 2**frac_bits) for value in row.flatten().tolist()]
        for row in layer(xin.float())
    ]
    assert expected == [
        model_pooling(mode, s, channels, kernel, stride) for s in stimuli
    ], "the layer and the reference do not match"
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design(name="1").save_to(build_dir, take_vhdl=False)
    assert sorted(file.name for file in build_dir.glob("*.v")) == [f"{mode}_1.v"]
    _run(
        cocotb_test_fixture,
        mode,
        total_bits,
        channels,
        length,
        kernel,
        stride,
        False,
        f"{mode.upper()}_1",
    )
