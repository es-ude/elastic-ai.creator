"""Tests of CONV1D_BRAM.

cocotb finds the testbench conv1d_bram_tb only as a member of this module.
"""

import shutil
from importlib.resources import files
from pathlib import Path

import cocotb
import numpy as np
import pytest
import torch
from cocotb.triggers import ClockCycles

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn.fixed_point.conv1d.layer.conv1d import Conv1d
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import bram, conv1d, mac, multipliers
from elasticai.creator_plugins.bram.utils import write_mem_file
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    TEMPLATE_BIAS,
    TEMPLATE_WEIGHTS,
    computation_cycles,
    flatten,
    pool_reference,
    random_values,
    reference,
    run_conv1d,
    start_clock,
)
from elasticai.creator_plugins.conv1d.utils import (
    build_parameter_memory,
    load_and_plugin,
)
from elasticai.creator_plugins.mac.utils import estimate_bits_oversize


async def write_parameters(dut, words: list[int]) -> None:
    for address, word in enumerate(words):
        dut.PARAM_ADR.value = address
        dut.PARAM_DIN.value = word
        dut.PARAM_WE.value = 1
        await ClockCycles(dut.CLK_SYS, 1)
    dut.PARAM_WE.value = 0
    await ClockCycles(dut.CLK_SYS, 2)


@cocotb.test()
@eai_testbench
async def conv1d_bram_tb(
    dut,
    bitwidth: int,
    data_in: list[list[int]],
    expected_in: list[list[int]],
    param_words: list[int],
    expected_after_write: list[list[int]],
    cycles: int,
    **_,
):
    start_clock(dut)
    if expected_in:
        await run_conv1d(dut, bitwidth, data_in, expected_in, cycles)
    if param_words:
        dut.RSTN.value = 0
        await ClockCycles(dut.CLK_SYS, 4)
        dut.RSTN.value = 1
        await ClockCycles(dut.CLK_SYS, 2)
        await write_parameters(dut, param_words)
        await run_conv1d(dut, bitwidth, data_in, expected_after_write, cycles)


def test_memory_words_hold_num_mult_weights_followed_by_the_bias() -> None:
    weights = [[[1, -2], [3, 4]], [[5, 6], [7, -8]]]
    words = build_parameter_memory(weights, [9, -1], bitwidth=8, num_mult=2)
    assert words == [0x07F8, 0x0506, 0x0304, 0x01FE, 0xFF, 0x09]


def test_memory_rejects_values_which_do_not_fit() -> None:
    with pytest.raises(ValueError):
        build_parameter_memory([[[200]]], [0], bitwidth=8, num_mult=1)


def test_memory_rejects_num_mult_without_full_groups() -> None:
    with pytest.raises(ValueError):
        build_parameter_memory([[[1, 2, 3]]], [0], bitwidth=8, num_mult=2)


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with the parameters which conv1d_bram.v contains, weights and bias are written at runtime."""
    bitwidth, ch_in, kernel_size, length = 8, 2, 2, 6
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
            "expected_in": [],
            "param_words": build_parameter_memory(
                weights, TEMPLATE_BIAS, bitwidth, num_mult=1
            ),
            "expected_after_write": [
                reference(weights, TEMPLATE_BIAS, d, bitwidth, 0, 0) for d in data
            ],
            "cycles": computation_cycles(
                ch_in, len(TEMPLATE_BIAS), kernel_size, length, num_mult=1
            )
            + 1,
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(conv1d, "verilog/conv1d_bram.v")
    cocotb_test_fixture.add_srcs_from_package(bram, "verilog/bram_dual_port.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "CONV1D_BRAM",
        files=[Path(str(files(conv1d))) / "verilog/conv1d_bram.v"],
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
    new_weights: list[list[list[int]]] | None = None,
    new_bias: list[int] | None = None,
    estimate_oversize: bool = True,
    pool_mode: int = 0,
    pool_size: int = 1,
    pool_step: int | None = None,
) -> None:
    ch_out, ch_in, kernel_size = np.asarray(weights).shape
    artifact_dir = fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"
    mem_file = "conv1d_bram_0_params.mem"
    write_mem_file(
        artifact_dir / mem_file,
        data=build_parameter_memory(weights, bias, bitwidth, num_mult),
        bitwidth=bitwidth * num_mult,
    )
    oversize = {}
    if estimate_oversize:
        all_weights = list(weights) + list(new_weights or [])
        oversize["BITS_OVERSIZE"] = estimate_bits_oversize(
            weights=[flatten(kernels) for kernels in all_weights],
            bias=list(bias) + list(new_bias or []),
            bitwidth=bitwidth,
            bits_scale_bias=scale,
            bits_scale_dout=scale,
        )
    load_and_plugin(
        type="conv1d_bram",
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
            "BRAM_PATH": mem_file,
        },
        packages=["conv1d"],
        path2save=build_dir,
    )
    assert sorted(file.name for file in build_dir.glob("*.v")) == [
        "bram_dual.v",
        "conv1d_bram_0.v",
        "mac_core.v",
        "mult_dsp_signed.v",
    ]

    has_new = new_weights is not None and new_bias is not None
    fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected_in": [
                pool_reference(
                    reference(weights, bias, d, bitwidth, scale, scale, stride),
                    ch_out,
                    pool_mode,
                    pool_size,
                    pool_step,
                )
                for d in data
            ],
            "param_words": (
                build_parameter_memory(new_weights, new_bias, bitwidth, num_mult)
                if has_new
                else []
            ),
            "expected_after_write": (
                [
                    pool_reference(
                        reference(
                            new_weights, new_bias, d, bitwidth, scale, scale, stride
                        ),
                        ch_out,
                        pool_mode,
                        pool_size,
                        pool_step,
                    )
                    for d in data
                ]
                if has_new
                else []
            ),
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            )
            + 1,
        }
    )
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(fixture, "CONV1D_BRAM_0")
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (12, 3, 4, 4, 15, 4, 3),
        (8, 1, 1, 2, 4, 2, 1),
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
    shape = (ch_out, ch_in, kernel_size)
    build_and_run(
        cocotb_test_fixture,
        bitwidth=bitwidth,
        length=length,
        weights=random_values(rng, bitwidth - 2, shape),
        bias=random_values(rng, bitwidth, ch_out),
        num_mult=num_mult,
        scale=bitwidth - 2,
        data=[random_values(rng, bitwidth, (ch_in, length)) for _ in range(5)],
        stride=stride,
        new_weights=random_values(rng, bitwidth - 2, shape),
        new_bias=random_values(rng, bitwidth, ch_out),
    )


@pytest.mark.simulation
@pytest.mark.parametrize("estimate_oversize", [False, True])
@pytest.mark.parametrize(
    "ch_in, ch_out, kernel_size, length, num_mult",
    [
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
        (10, 7, 3, 4, 4, 15, 12, 3),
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
    layer.create_design("1").save_to(
        build_dir, take_vhdl=False, num_mult=num_mult, use_bram=True
    )
    shutil.copy(build_dir / "1_params.mem", cocotb_test_fixture.get_artifact_dir())

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected_in": expected,
            "param_words": [],
            "expected_after_write": [],
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            )
            + 1,
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "CONV1D_BRAM_1")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, kernel_size, length, num_mult, stride, pool_mode, pool_size, pool_step",
    [
        (8, 2, 3, 4, 20, 2, 2, 2, 4, None),
        (8, 1, 8, 8, 196, 2, 6, 2, 4, None),
        (8, 2, 3, 4, 20, 2, 2, 1, 3, 1),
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
    build_and_run(
        cocotb_test_fixture,
        bitwidth=bitwidth,
        length=length,
        weights=random_values(rng, bitwidth - 2, (ch_out, ch_in, kernel_size)),
        bias=random_values(rng, bitwidth, ch_out),
        num_mult=num_mult,
        scale=bitwidth - 2,
        data=[random_values(rng, bitwidth, (ch_in, length)) for _ in range(4)],
        stride=stride,
        pool_mode=pool_mode,
        pool_size=pool_size,
        pool_step=pool_step,
    )
