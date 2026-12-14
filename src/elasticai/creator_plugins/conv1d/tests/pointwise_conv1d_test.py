"""Tests of POINTWISE_CONV1D_ARRAY and of the layers which use it.

cocotb finds the testbench pointwise_conv1d_tb only as a member of this module.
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
    BatchNormedPointwiseConv1d,
    PointwiseConv1d,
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
from elasticai.creator_plugins.conv1d.utils import (
    load_and_plugin,
    pointwise_weights_in_hardware_order,
)


def pointwise_cycles(
    ch_in: int, ch_out: int, length: int, num_mult: int, extra: int = 2
) -> int:
    return ch_out * length * -(-ch_in // num_mult) + extra


def pointwise_reference(
    weights: list[list[int]],
    bias: list[int],
    data: list[list[int]],
    bitwidth: int,
    scale: int,
) -> list[int]:
    return reference(
        [[[w] for w in row] for row in weights], bias, data, bitwidth, scale, scale
    )


@cocotb.test()
@eai_testbench
async def pointwise_conv1d_tb(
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
    bitwidth, ch_in, ch_out, length = 8, 2, 3, 6
    weights = [[-6, 5], [-4, 3], [-2, 1]]
    bias = [3, 2, 1]
    rng = np.random.default_rng(0)
    data = [rng.integers(-8, 8, (ch_in, length)).tolist() for _ in range(4)]

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                pointwise_reference(weights, bias, d, bitwidth, 0) for d in data
            ],
            "cycles": pointwise_cycles(ch_in, ch_out, length, 1),
        }
    )
    cocotb_test_fixture.clear_srcs()
    add_template_roms(cocotb_test_fixture, bitwidth, flatten(weights), bias)
    cocotb_test_fixture.add_srcs_from_package(
        conv1d, "verilog/pointwise_conv1d_array.v"
    )
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "POINTWISE_CONV1D_ARRAY",
        files=[Path(str(files(conv1d))) / "verilog/pointwise_conv1d_array.v"],
    )
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, length, num_mult, pool_mode, pool_size, pool_step",
    [
        (12, 5, 4, 9, 3, 2, 2, 2),
    ],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    ch_in: int,
    ch_out: int,
    length: int,
    num_mult: int,
    pool_mode: int,
    pool_size: int,
    pool_step: int,
) -> None:
    """NUM_MULT does not divide CH_IN, the weights are padded"""
    rng = np.random.default_rng(1)
    scale = bitwidth - 2
    weights = random_values(rng, bitwidth - 2, (ch_out, ch_in))
    bias = random_values(rng, bitwidth, ch_out)
    data = [random_values(rng, bitwidth, (ch_in, length)) for _ in range(5)]
    converter = int_converter(total_bits=bitwidth, signed=True)
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="pointwise_conv1d_array",
        id="0",
        params={
            "BITWIDTH": bitwidth,
            "LENGTH": length,
            "CH_IN": ch_in,
            "CH_OUT": ch_out,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": scale,
            "BITS_SCALE_DOUT": scale,
            "POOL_MODE": pool_mode,
            "POOL_SIZE": pool_size,
            "POOL_STEP": pool_step,
            "WEIGHTS": converter.integer_to_decimal_string_array_verilog(
                list(reversed(pointwise_weights_in_hardware_order(weights, num_mult)))
            ),
            "BIAS": converter.integer_to_decimal_string_array_verilog(bias),
        },
        packages=["conv1d"],
        path2save=build_dir,
    )
    assert sorted(file.name for file in build_dir.glob("*.v")) == [
        "lutrom_single_port_0_bias.v",
        "lutrom_single_port_0_weights.v",
        "mac_core.v",
        "mult_dsp_signed.v",
        "pointwise_conv1d_array_0.v",
    ]

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                pool_reference(
                    pointwise_reference(weights, bias, d, bitwidth, scale),
                    ch_out,
                    pool_mode,
                    pool_size,
                    pool_step,
                )
                for d in data
            ],
            "cycles": pointwise_cycles(ch_in, ch_out, length, num_mult),
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "POINTWISE_CONV1D_ARRAY_0")
    cocotb_test_fixture.run(params={}, defines={})


def run_layer(
    fixture: CocotbTestFixture,
    layer: PointwiseConv1d | BatchNormedPointwiseConv1d,
    bitwidth: int,
    frac_bits: int,
    ch_in: int,
    ch_out: int,
    length: int,
    num_mult: int,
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
            "cycles": pointwise_cycles(
                ch_in, ch_out, length, num_mult, extra=3 if use_bram else 2
            ),
        }
    )
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(
        fixture, f"POINTWISE_CONV1D_{'BRAM' if use_bram else 'ARRAY'}_1"
    )
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, frac_bits, ch_in, ch_out, length, num_mult",
    [
        (10, 7, 6, 4, 7, 4),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    frac_bits: int,
    ch_in: int,
    ch_out: int,
    length: int,
    num_mult: int,
) -> None:
    torch.manual_seed(2)
    layer = PointwiseConv1d(
        total_bits=bitwidth,
        frac_bits=frac_bits,
        in_channels=ch_in,
        out_channels=ch_out,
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
        length,
        num_mult,
        use_bram=False,
    )


@pytest.mark.simulation
def test_codesign_batch_norm(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The normalization is folded into the weights and the bias"""
    bitwidth, frac_bits, ch_in, ch_out, length = 10, 7, 5, 3, 6
    torch.manual_seed(4)
    layer = BatchNormedPointwiseConv1d(
        total_bits=bitwidth,
        frac_bits=frac_bits,
        in_channels=ch_in,
        out_channels=ch_out,
    )
    with torch.no_grad():
        layer.conv_weight.uniform_(-0.6, 0.6)
        layer.conv_bias.uniform_(-0.6, 0.6)
        cast(torch.Tensor, layer._batch_norm.running_mean).uniform_(-0.2, 0.2)
        cast(torch.Tensor, layer._batch_norm.running_var).uniform_(0.5, 1.5)
        layer.bn_weight.uniform_(0.6, 1.2)
        layer.bn_bias.uniform_(-0.2, 0.2)
    run_layer(
        cocotb_test_fixture,
        layer,
        bitwidth,
        frac_bits,
        ch_in,
        ch_out,
        length,
        num_mult=2,
        use_bram=False,
    )
