"""Co-design test of CONV1D_ARRAY with BatchNormedConv1d.

cocotb finds the testbench conv1d_tb only as a member of this module, so it has to
be imported although no test uses its name.
"""

import numpy as np
import pytest
import torch

from elasticai.creator.nn.fixed_point.conv1d.layer.batch_normed_conv1d import (
    BatchNormedConv1d,
)
from elasticai.creator.testing import CocotbTestFixture
from elasticai.creator_plugins.conv1d.tests.conv1d_test import (
    computation_cycles,
    conv1d_tb,
    flatten,
)

__all__ = ["conv1d_tb"]


def batch_normed_layer(
    bitwidth: int,
    frac_bits: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    length: int,
    stride: int,
    affine: bool,
    bias: bool,
) -> tuple[BatchNormedConv1d, list]:
    """Layer with calibrated batch norm in eval mode and integer test inputs."""
    torch.manual_seed(4)
    layer = BatchNormedConv1d(
        total_bits=bitwidth,
        frac_bits=frac_bits,
        in_channels=ch_in,
        out_channels=ch_out,
        signal_length=length,
        kernel_size=kernel_size,
        stride=stride,
        bn_affine=affine,
        bias=bias,
    )
    rng = np.random.default_rng(5)
    limit = 2**frac_bits
    calibration = rng.integers(-limit, limit, (256, ch_in, length)) / 2**frac_bits
    with torch.no_grad():
        if affine:
            layer.bn_weight.uniform_(0.3, 0.6)
            layer.bn_bias.uniform_(-0.2, 0.2)
        layer.train()
        for _ in range(20):
            layer(torch.tensor(calibration, dtype=torch.float32))
    layer.eval()
    data = rng.integers(-limit, limit, (8, ch_in, length)).tolist()
    return layer, data


def run_software(layer: BatchNormedConv1d, data: list, frac_bits: int) -> list:
    inputs = torch.tensor(data, dtype=torch.float32) / 2**frac_bits
    with torch.no_grad():
        outputs = layer(inputs) * 2**frac_bits
    assert torch.equal(outputs, outputs.round())
    return [flatten(output.int().tolist()) for output in outputs]


BATCH_NORM_CASES = [
    (8, 4, 1, 3, 3, 8, 1, 1, True, True),
    (8, 5, 2, 3, 3, 12, 2, 2, False, True),
    (12, 9, 3, 2, 4, 11, 4, 1, True, False),
    (16, 14, 4, 4, 5, 20, 4, 3, True, True),
]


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
    layer.create_design("2").save_to(build_dir, take_vhdl=False, num_mult=num_mult)

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "data_in": [flatten(d) for d in data],
            "expected": expected,
            "cycles": computation_cycles(
                ch_in, ch_out, kernel_size, length, num_mult, stride
            ),
        }
    )
    cocotb_test_fixture.set_top_module_name("CONV1D_ARRAY_2")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
