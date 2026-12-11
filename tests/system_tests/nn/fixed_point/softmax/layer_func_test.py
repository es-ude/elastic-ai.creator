import pytest
import torch

from elasticai.creator.nn.fixed_point import Softmax
from elasticai.creator.nn.fixed_point.softmax.layer import exp_table


def test_exp_table_starts_at_one_and_ends_before_zero() -> None:
    table = exp_table(total_bits=8, frac_bits=2, exp_frac_bits=4)

    assert table[0] == 16
    assert table == sorted(table, reverse=True)
    assert table[-1] > 0
    assert len(table) == 14


def test_is_close_to_float_softmax() -> None:
    layer = Softmax(total_bits=8, frac_bits=4)
    step = 2.0**-4
    x = torch.randint(-40, 40, (50, 6)) * step

    actual = layer(x)
    difference = torch.softmax(x, dim=-1) - actual

    assert difference.min() > -0.26 * step
    assert difference.max() < 1.01 * step


def test_one_value_alone_saturates_to_one() -> None:
    layer = Softmax(total_bits=8, frac_bits=4)

    assert layer(torch.tensor([[2.5]])).tolist() == [[1.0]]


def test_one_saturates_to_the_largest_value_without_integer_bits() -> None:
    layer = Softmax(total_bits=4, frac_bits=3)

    assert layer(torch.tensor([[0.5]])).tolist() == [[0.875]]


def test_rejects_scalar() -> None:
    with pytest.raises(ValueError):
        Softmax(total_bits=8, frac_bits=4)(torch.tensor(1.0))


def test_takes_the_number_of_values_from_the_input() -> None:
    layer = Softmax(total_bits=8, frac_bits=4)

    layer(torch.zeros(2, 4))

    assert layer.in_features == 4


def test_design_needs_a_forward_pass() -> None:
    with pytest.raises(RuntimeError, match="forward pass"):
        Softmax(total_bits=8, frac_bits=4).create_design("s")


def test_rejects_too_many_exp_frac_bits() -> None:
    with pytest.raises(ValueError, match="exp_frac_bits"):
        Softmax(total_bits=24, frac_bits=8)


def test_reciprocal_table_is_exact_for_powers_of_two() -> None:
    layer = Softmax(total_bits=8, frac_bits=4)

    assert layer.lut_recip[0] == 2 ** (4 + 4)
    assert layer.lut_recip == sorted(layer.lut_recip, reverse=True)


def test_has_no_vhdl_export(tmp_path) -> None:
    layer = Softmax(total_bits=8, frac_bits=4)
    layer(torch.zeros(1, 3))
    design = layer.create_design("s")

    with pytest.raises(NotImplementedError):
        design.save_to(tmp_path, take_vhdl=True)
