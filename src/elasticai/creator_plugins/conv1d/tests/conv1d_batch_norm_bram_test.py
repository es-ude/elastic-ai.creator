"""Co-design test of CONV1D_BRAM with BatchNormedConv1d.

cocotb finds the testbench conv1d_tb only as a member of this module, so it has to
be imported although no test uses its name.
"""

import shutil

import pytest

from elasticai.creator.testing import CocotbTestFixture
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins.conv1d.tests.conv1d_batch_norm_test import (
    BATCH_NORM_CASES,
    batch_normed_layer,
    run_software,
)
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    computation_cycles,
    conv1d_tb,
    flatten,
)

__all__ = ["conv1d_tb"]


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, frac_bits, ch_in, ch_out, kernel_size, length, num_mult, stride, "
    "affine, bias",
    BATCH_NORM_CASES,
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
    affine: bool,
    bias: bool,
) -> None:
    layer, data = batch_normed_layer(
        bitwidth, frac_bits, ch_in, ch_out, kernel_size, length, stride, affine, bias
    )
    expected = run_software(layer, data, frac_bits)
    limits = (-(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1)
    values = flatten(expected)
    assert len([v for v in values if v not in limits]) > len(values) // 2
    assert len(set(values)) > 10

    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"
    layer.create_design("2").save_to(
        build_dir, take_vhdl=False, num_mult=num_mult, use_bram=True
    )
    shutil.copy(build_dir / "2_params.mem", cocotb_test_fixture.get_artifact_dir())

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
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(cocotb_test_fixture, "CONV1D_BRAM_2")
    cocotb_test_fixture.run(params={}, defines={})
