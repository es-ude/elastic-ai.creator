"""Tests of GROUPED_CONV1D_BRAM.

cocotb finds the testbench grouped_conv1d_bram_tb only as a member of this module.
"""

import shutil

import cocotb
import numpy as np
import pytest
import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn.fixed_point.conv1d.layer.conv1d import Conv1d
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    computation_cycles,
    flatten,
    random_values,
    run_conv1d,
    start_clock,
)


@cocotb.test()
@eai_testbench
async def grouped_conv1d_bram_tb(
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
    "bitwidth, frac_bits, groups, ch_in, ch_out, kernel_size, length, num_mult, stride",
    [
        (10, 7, 2, 4, 6, 4, 15, 8, 3),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    frac_bits: int,
    groups: int,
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
        groups=groups,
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
                ch_in // groups, ch_out, kernel_size, length, num_mult, stride
            )
            + 1,
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "GROUPED_CONV1D_BRAM_1")
    cocotb_test_fixture.run(params={}, defines={})
