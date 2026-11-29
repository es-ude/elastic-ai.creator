import numpy as np
import pytest

from elasticai.creator.testing import CocotbTestFixture
from elasticai.creator_plugins import bram, linear, mac, multipliers
from elasticai.creator_plugins.linear.utils import build_parameter_memory

from .linear_bram_test import (
    SIZES,
    build_and_run,
    compare_with_linear_array,
    linear_bram_tb,
    linear_equivalence_tb,
    model_linear,
    random_data,
    random_parameters,
)

__all__ = ["linear_bram_tb", "linear_equivalence_tb"]


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [(8, 4, 3, 1), (8, 4, 3, 2), (8, 4, 1, 2), (12, 40, 8, 2)],
)
def test_pipelined(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    rng = np.random.default_rng(size_input * size_output + num_mult)
    frac_bits = bitwidth // 2
    weights, bias = random_parameters(rng, bitwidth, size_input, size_output)
    new_weights, new_bias = random_parameters(rng, bitwidth, size_input, size_output)
    data_in = random_data(rng, bitwidth, size_input)

    build_and_run(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        frac_bits,
        preload=build_parameter_memory(weights, bias, bitwidth, num_mult),
        data_in=data_in,
        expected_in=model_linear(weights, bias, data_in, bitwidth, frac_bits),
        param_words=build_parameter_memory(new_weights, new_bias, bitwidth, num_mult),
        expected_after_write=model_linear(
            new_weights, new_bias, data_in, bitwidth, frac_bits
        ),
        is_pipelined=True,
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [(8, 4, 3, 1), (8, 4, 3, 2)],
)
def test_pipelined_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    rng = np.random.default_rng(size_input * size_output + num_mult)
    frac_bits = bitwidth // 2
    weights, bias = random_parameters(rng, bitwidth, size_input, size_output)
    data_in = random_data(rng, bitwidth, size_input)

    cocotb_test_fixture.write(
        {
            "data_in": data_in,
            "expected_in": [],
            "param_words": build_parameter_memory(weights, bias, bitwidth, num_mult),
            "expected_after_write": model_linear(
                weights, bias, data_in, bitwidth, frac_bits
            ),
            "is_pipelined": True,
        }
    )
    cocotb_test_fixture.set_top_module_name("LINEAR_BRAM_PIPELINED")
    cocotb_test_fixture.clear_srcs()
    for package, file in (
        (linear, "linear_bram_pipelined.v"),
        (linear, "linear_bram.v"),
        (mac, "mac_bram.v"),
        (mac, "mac_core.v"),
        (bram, "bram_dual_port.v"),
        (multipliers, "mult_dsp_signed.v"),
    ):
        cocotb_test_fixture.add_srcs_from_package(package, f"verilog/{file}")
    cocotb_test_fixture.run(
        params={
            "BITWIDTH": bitwidth,
            "NUM_MULT": num_mult,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
            "BITS_SCALE_BIAS": frac_bits,
            "BITS_SCALE_DOUT": frac_bits,
        },
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, size_input, size_output, num_mult", SIZES)
def test_same_results_as_linear_array_pipelined(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    compare_with_linear_array(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        is_pipelined=True,
    )
