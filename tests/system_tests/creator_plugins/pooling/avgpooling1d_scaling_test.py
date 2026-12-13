import pytest
import torch

from elasticai.creator.nn.fixed_point import AvgPooling1d


@pytest.mark.parametrize("kernel_size", [1, 2, 4, 8, 16])
def test_hardware_accepts_windows_of_a_power_of_two(kernel_size: int) -> None:
    layer = AvgPooling1d(total_bits=8, frac_bits=0, kernel_size=kernel_size)
    layer(torch.zeros(1, 2, 32))

    design = layer.create_design("1")

    assert design.in_feature_num == 64
    assert design.out_feature_num == 2 * (32 // kernel_size)


@pytest.mark.parametrize("kernel_size", [3, 5, 6, 7, 12])
def test_hardware_rejects_other_window_sizes(kernel_size: int) -> None:
    layer = AvgPooling1d(total_bits=8, frac_bits=0, kernel_size=kernel_size)
    layer(torch.zeros(1, 2, 32))

    with pytest.raises(NotImplementedError, match="power of two"):
        layer.create_design("1")


def test_global_average_needs_a_length_of_a_power_of_two() -> None:
    layer = AvgPooling1d(total_bits=8, frac_bits=0)
    layer(torch.zeros(1, 1, 5))

    with pytest.raises(NotImplementedError):
        layer.create_design("1")


def test_software_layer_is_not_restricted() -> None:
    layer = AvgPooling1d(total_bits=8, frac_bits=0, kernel_size=3)

    assert layer(torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]])).tolist() == [
        [[2.0, 5.0]]
    ]
