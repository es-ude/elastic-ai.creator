"""Tests of CONV1D_BRAM.

cocotb finds the testbench conv1d_tb only as a member of this module, so it has to
be imported although no test uses its name.
"""

import shutil

import numpy as np
import pytest
import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn.fixed_point.conv1d.layer.conv1d import Conv1d
from elasticai.creator.testing import CocotbTestFixture
from elasticai.creator_plugins.bram.utils import write_mem_file
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    computation_cycles,
    conv1d_tb,
    flatten,
    random_values,
    reference,
)
from elasticai.creator_plugins.conv1d.utils import (
    build_parameter_memory,
    load_and_plugin,
)
from elasticai.creator_plugins.mac.utils import estimate_bits_oversize

__all__ = ["conv1d_tb"]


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
@pytest.mark.parametrize(
    "bitwidth, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (8, 1, 2, 3, 8, 1, 1),
        (12, 3, 4, 4, 15, 4, 3),
        (8, 2, 3, 3, 9, 6, 2),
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
    scale = bitwidth - 2
    weights = random_values(rng, bitwidth - 2, (ch_out, ch_in, kernel_size))
    bias = random_values(rng, bitwidth, ch_out)
    data = [random_values(rng, bitwidth, (ch_in, length)) for _ in range(5)]
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    mem_file = "conv1d_bram_0_params.mem"
    write_mem_file(
        cocotb_test_fixture.get_artifact_dir() / mem_file,
        data=build_parameter_memory(weights, bias, bitwidth, num_mult),
        bitwidth=bitwidth * num_mult,
    )
    load_and_plugin(
        type="conv1d_bram",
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
            "BITS_OVERSIZE": estimate_bits_oversize(
                weights=[flatten(kernels) for kernels in weights],
                bias=bias,
                bitwidth=bitwidth,
                bits_scale_bias=scale,
                bits_scale_dout=scale,
            ),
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
    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": [
                reference(weights, bias, d, bitwidth, scale, scale, stride)
                for d in data
            ],
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            )
            + 1,
        }
    )
    cocotb_test_fixture.set_top_module_name("CONV1D_BRAM_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, frac_bits, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (8, 5, 1, 2, 3, 8, 1, 1),
        (10, 7, 3, 4, 4, 11, 4, 1),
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
        signal_length=length,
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
            "expected": expected,
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            )
            + 1,
        }
    )
    cocotb_test_fixture.set_top_module_name("CONV1D_BRAM_1")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
