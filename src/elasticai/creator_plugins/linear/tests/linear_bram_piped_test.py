import numpy as np
import pytest

from elasticai.creator.testing import CocotbTestFixture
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
    [(8, 4, 3, 1), (12, 40, 8, 2)],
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
    [*SIZES, (8, 6, 3, 1), (8, 8, 2, 2)],
)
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
