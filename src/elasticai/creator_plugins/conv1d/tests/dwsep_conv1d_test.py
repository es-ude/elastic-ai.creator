"""Tests of DWSEP_CONV1D_ARRAY and of the layers which use it.

cocotb finds the testbench dwsep_conv1d_tb only as a member of this module.
"""

import shutil
from importlib.resources import files
from pathlib import Path
from typing import cast

import cocotb
import numpy as np
import pytest
import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams, int_converter
from elasticai.creator.nn.fixed_point import (
    BatchNormedDepthwiseSeparableConv1d,
    DepthwiseSeparableConv1d,
)
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import conv1d, mac, multipliers
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    add_template_roms,
    flatten,
    pool_reference,
    random_values,
    reference,
    run_conv1d,
    start_clock,
)
from elasticai.creator_plugins.conv1d.tests.grouped_conv1d_test import (
    grouped_reference,
)
from elasticai.creator_plugins.conv1d.utils import (
    load_and_plugin,
    separable_weights_in_hardware_order,
)


def separable_cycles(
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    stride: int = 1,
    extra: int = 4,
) -> int:
    """Cycles from the start to DATA_VALID: the chunks of both phases and the wait for the buffer"""
    positions = (length - kernel_size) // stride + 1
    chunks_depthwise = -(-kernel_size // num_mult)
    chunks_pointwise = -(-ch_in // num_mult)
    return positions * (ch_in * chunks_depthwise + ch_out * chunks_pointwise) + extra


def separable_reference(
    depthwise: list[list[int]],
    depthwise_bias: list[int],
    pointwise: list[list[int]],
    pointwise_bias: list[int],
    data: list[list[int]],
    bitwidth: int,
    scale: int,
    stride: int = 1,
) -> list[int]:
    """Depthwise convolution, saturated to the bitwidth, then the pointwise convolution"""
    middle = grouped_reference(
        [[kernel] for kernel in depthwise],
        depthwise_bias,
        data,
        len(depthwise),
        bitwidth,
        scale,
        stride,
    )
    positions = len(middle) // len(depthwise)
    channels = [
        middle[c * positions : (c + 1) * positions] for c in range(len(depthwise))
    ]
    return reference(
        [[[w] for w in row] for row in pointwise],
        pointwise_bias,
        channels,
        bitwidth,
        scale,
        scale,
    )


@cocotb.test()
@eai_testbench
async def dwsep_conv1d_tb(
    dut,
    bitwidth: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
    **_,
):
    start_clock(dut)
    await run_conv1d(dut, bitwidth, data_in, expected, cycles)


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with its default parameters and the weights and bias of the two ROM modules."""
    bitwidth, ch_in, ch_out, kernel_size, length = 8, 2, 3, 2, 6
    depthwise = [[-4, 3], [-2, 1]]
    depthwise_bias = [2, 1]
    pointwise = [[-10, 9], [-8, 7], [-6, 5]]
    pointwise_bias = [5, 4, 3]
    rng = np.random.default_rng(0)
    data = [rng.integers(-8, 8, (ch_in, length)).tolist() for _ in range(4)]

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                separable_reference(
                    depthwise, depthwise_bias, pointwise, pointwise_bias, d, bitwidth, 0
                )
                for d in data
            ],
            "cycles": separable_cycles(ch_in, ch_out, kernel_size, length, 1),
        }
    )
    cocotb_test_fixture.clear_srcs()
    add_template_roms(
        cocotb_test_fixture,
        bitwidth,
        [*flatten(pointwise), *flatten(depthwise)],
        [*pointwise_bias, *depthwise_bias],
    )
    cocotb_test_fixture.add_srcs_from_package(conv1d, "verilog/dwsep_conv1d_array.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "DWSEP_CONV1D_ARRAY",
        files=[Path(str(files(conv1d))) / "verilog/dwsep_conv1d_array.v"],
    )
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, kernel_size, length, num_mult, stride, pool_mode, pool_size, pool_step",
    [
        (12, 5, 4, 3, 13, 4, 2, 1, 2, 1),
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
    pool_mode: int,
    pool_size: int,
    pool_step: int,
) -> None:
    """NUM_MULT divides neither KERNEL_SIZE nor CH_IN, the weights are padded"""
    rng = np.random.default_rng(1)
    scale = bitwidth - 2
    depthwise = random_values(rng, bitwidth - 2, (ch_in, kernel_size))
    depthwise_bias = random_values(rng, bitwidth, ch_in)
    pointwise = random_values(rng, bitwidth - 2, (ch_out, ch_in))
    pointwise_bias = random_values(rng, bitwidth, ch_out)
    data = [random_values(rng, bitwidth, (ch_in, length)) for _ in range(5)]
    converter = int_converter(total_bits=bitwidth, signed=True)
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="dwsep_conv1d_array",
        id="0",
        params={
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
            "POOL_STEP": pool_step,
            "WEIGHTS": converter.integer_to_decimal_string_array_verilog(
                list(
                    reversed(
                        separable_weights_in_hardware_order(
                            depthwise, pointwise, num_mult
                        )
                    )
                )
            ),
            "BIAS": converter.integer_to_decimal_string_array_verilog(
                [*pointwise_bias, *depthwise_bias]
            ),
        },
        packages=["conv1d"],
        path2save=build_dir,
    )
    assert sorted(file.name for file in build_dir.glob("*.v")) == [
        "dwsep_conv1d_array_0.v",
        "lutrom_single_port_0_bias.v",
        "lutrom_single_port_0_weights.v",
        "mac_core.v",
        "mult_dsp_signed.v",
    ]

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                pool_reference(
                    separable_reference(
                        depthwise,
                        depthwise_bias,
                        pointwise,
                        pointwise_bias,
                        d,
                        bitwidth,
                        scale,
                        stride,
                    ),
                    ch_out,
                    pool_mode,
                    pool_size,
                    pool_step,
                )
                for d in data
            ],
            "cycles": separable_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            ),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "DWSEP_CONV1D_ARRAY_0")
    cocotb_test_fixture.run(params={}, defines={})


def run_layer(
    fixture: CocotbTestFixture,
    layer: DepthwiseSeparableConv1d | BatchNormedDepthwiseSeparableConv1d,
    bitwidth: int,
    frac_bits: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    num_mult: int,
    stride: int,
    use_bram: bool,
) -> None:
    fxp = FxpParams(total_bits=bitwidth, frac_bits=frac_bits, signed=True)
    arithmetic = FxpArithmetic(fxp_params=fxp)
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

    build_dir = fixture.get_artifact_dir() / "verilog"
    layer.create_design("1").save_to(
        build_dir, take_vhdl=False, num_mult=num_mult, use_bram=use_bram
    )
    if use_bram:
        shutil.copy(build_dir / "1_params.mem", fixture.get_artifact_dir())

    fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": expected,
            "cycles": separable_cycles(
                ch_in,
                ch_out,
                kernel_size,
                length,
                num_mult,
                stride,
                extra=6 if use_bram else 4,
            ),
        }
    )
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(
        fixture, f"DWSEP_CONV1D_{'BRAM' if use_bram else 'ARRAY'}_1"
    )
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, frac_bits, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (10, 7, 3, 4, 3, 11, 2, 2),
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
    torch.manual_seed(2)
    layer = DepthwiseSeparableConv1d(
        total_bits=bitwidth,
        frac_bits=frac_bits,
        in_channels=ch_in,
        out_channels=ch_out,
        kernel_size=kernel_size,
        stride=stride,
    )
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(-0.6, 0.6)
    run_layer(
        cocotb_test_fixture,
        layer,
        bitwidth,
        frac_bits,
        ch_in,
        ch_out,
        kernel_size,
        length,
        num_mult,
        stride,
        use_bram=False,
    )


@pytest.mark.simulation
def test_codesign_batch_norm(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The normalization is folded into the pointwise convolution"""
    bitwidth, frac_bits, ch_in, ch_out, kernel_size, length = 10, 7, 4, 3, 2, 9
    torch.manual_seed(4)
    layer = BatchNormedDepthwiseSeparableConv1d(
        total_bits=bitwidth,
        frac_bits=frac_bits,
        in_channels=ch_in,
        out_channels=ch_out,
        kernel_size=kernel_size,
    )
    with torch.no_grad():
        for parameter in layer.depthwise.parameters():
            parameter.uniform_(-0.6, 0.6)
        for parameter in layer.pointwise.parameters():
            parameter.uniform_(-0.6, 0.6)
        cast(torch.Tensor, layer.batch_norm.running_mean).uniform_(-0.2, 0.2)
        cast(torch.Tensor, layer.batch_norm.running_var).uniform_(0.5, 1.5)
        layer.batch_norm.weight.uniform_(0.6, 1.2)
        layer.batch_norm.bias.uniform_(-0.2, 0.2)
    run_layer(
        cocotb_test_fixture,
        layer,
        bitwidth,
        frac_bits,
        ch_in,
        ch_out,
        kernel_size,
        length,
        num_mult=4,
        stride=1,
        use_bram=False,
    )
