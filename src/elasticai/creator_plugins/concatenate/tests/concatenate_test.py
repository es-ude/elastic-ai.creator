from random import Random

import cocotb
import pytest
import torch
from cocotb.triggers import Timer

from elasticai.creator.nn.fixed_point import Concatenate
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins import concatenate
from elasticai.creator_plugins.concatenate.utils import load_and_plugin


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


def build_stimuli(
    bitwidth: int, size_a: int, size_b: int
) -> list[tuple[list[int], list[int]]]:
    lower, upper = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    rand = Random(1)
    return [
        (
            [rand.randint(lower, upper) for _ in range(size_a)],
            [rand.randint(lower, upper) for _ in range(size_b)],
        )
        for _ in range(50)
    ]


@cocotb.test()
@eai_testbench
async def check_transfer_function(
    dut,
    bitwidth: int,
    stimuli: list,
    expected: list,
    **_,
):
    for (sample_a, sample_b), check in zip(stimuli, expected, strict=True):
        dut.A.value = pack(sample_a, bitwidth)
        dut.B.value = pack(sample_b, bitwidth)
        await Timer(2, unit="step")
        result = unpack_signed(dut.Q.value.to_unsigned(), len(check), bitwidth)
        assert result == check, f"input: {sample_a}, {sample_b}"


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, num_channels, num_inputs_a, num_inputs_b",
    [(8, 1, 3, 5), (6, 3, 4, 2)],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_channels: int,
    num_inputs_a: int,
    num_inputs_b: int,
):
    stimuli = build_stimuli(
        bitwidth, num_channels * num_inputs_a, num_channels * num_inputs_b
    )
    layer = Concatenate(total_bits=bitwidth)
    expected = []
    for sample_a, sample_b in stimuli:
        a = torch.tensor(sample_a).view(1, num_channels, num_inputs_a)
        b = torch.tensor(sample_b).view(1, num_channels, num_inputs_b)
        expected.append(layer(a, b).flatten().tolist())
    cocotb_test_fixture.write(
        {"bitwidth": bitwidth, "stimuli": stimuli, "expected": expected}
    )
    load_and_plugin(
        type="concatenate",
        id="1",
        params={
            "BITWIDTH": bitwidth,
            "NUM_CHANNELS": num_channels,
            "NUM_INPUTS_A": num_inputs_a,
            "NUM_INPUTS_B": num_inputs_b,
        },
        packages=["concatenate"],
        path2save=cocotb_test_fixture.get_artifact_dir() / "verilog",
    )
    cocotb_test_fixture.set_top_module_name("CONCATENATE_1")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


def test_design_takes_the_sizes_from_the_forward_pass(tmp_path) -> None:
    layer = Concatenate(total_bits=8)
    layer(torch.zeros(1, 2, 3), torch.zeros(1, 2, 5))

    layer.create_design("join").save_to(tmp_path, take_vhdl=False)

    text = (tmp_path / "concatenate_join.v").read_text()
    assert "parameter integer NUM_INPUTS_A = 3" in text
    assert "parameter integer NUM_INPUTS_B = 5" in text
    assert "parameter integer NUM_CHANNELS = 2" in text


def test_design_needs_a_forward_pass() -> None:
    with pytest.raises(RuntimeError):
        Concatenate(total_bits=8).create_design("join")


def test_design_rejects_another_dimension() -> None:
    layer = Concatenate(total_bits=8, dim=1)
    layer(torch.zeros(1, 2, 3), torch.zeros(1, 4, 3))

    with pytest.raises(NotImplementedError):
        layer.create_design("join")


def test_plugin_is_importable() -> None:
    assert concatenate.concatenate is not None
