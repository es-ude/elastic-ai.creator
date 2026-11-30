import pytest

from elasticai.creator.testing import CocotbTestFixture

from .linear_bram_test import (
    compare_with_linear_array,
    linear_bram_tb,
    linear_equivalence_tb,
    run_build,
    run_codesign,
    run_template,
)

__all__ = ["linear_bram_tb", "linear_equivalence_tb"]


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    run_template(cocotb_test_fixture, is_pipelined=True)


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (12, 40, 8, 2),
    ],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    run_build(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        is_pipelined=True,
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 2, 1),
        (12, 40, 8, 2),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_mult: int,
    size_input: int,
    size_output: int,
) -> None:
    run_codesign(
        cocotb_test_fixture,
        bitwidth,
        num_mult,
        size_input,
        size_output,
        is_pipelined=True,
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, size_input, size_output, num_mult",
    [
        (8, 4, 1, 1),
        (8, 4, 3, 2),
    ],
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
