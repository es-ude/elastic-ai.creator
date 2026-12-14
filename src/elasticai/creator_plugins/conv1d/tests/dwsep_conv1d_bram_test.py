"""Tests of DWSEP_CONV1D_BRAM.

cocotb finds the testbench dwsep_conv1d_bram_tb only as a member of this module.
"""

import cocotb
import pytest
import torch

from elasticai.creator.nn.fixed_point import DepthwiseSeparableConv1d
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    run_conv1d,
    start_clock,
)
from elasticai.creator_plugins.conv1d.tests.dwsep_conv1d_test import run_layer


@cocotb.test()
@eai_testbench
async def dwsep_conv1d_bram_tb(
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
@pytest.mark.parametrize(
    "bitwidth, frac_bits, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (10, 7, 5, 3, 4, 12, 3, 1),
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
        use_bram=True,
    )
