import pytest
import torch

from elasticai.creator.nn.fixed_point import MaxPooling2d


def test_ignores_samples_which_do_not_fill_a_window() -> None:
    layer = MaxPooling2d(kernel_size=2)
    x = torch.tensor(
        [[[[1.0, 5.0, 2.0, 0.0], [3.0, 4.0, -1.0, 7.0], [9.0, 9.0, 9.0, 9.0]]]]
    )

    assert layer(x).tolist() == [[[[5.0, 7.0]]]]


def test_rejects_kernel_below_one() -> None:
    with pytest.raises(ValueError):
        MaxPooling2d(kernel_size=0)


@pytest.mark.parametrize("kernel_size", [4, (4, 1), (1, 5)])
def test_rejects_kernel_which_does_not_fit(
    kernel_size: int | tuple[int, int],
) -> None:
    layer = MaxPooling2d(kernel_size=kernel_size)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 1, 3, 4))


@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 1, 3, 4, 2)])
def test_rejects_wrong_number_of_dimensions(shape: tuple[int, ...]) -> None:
    layer = MaxPooling2d(kernel_size=2)

    with pytest.raises(ValueError):
        layer(torch.zeros(shape))


def test_has_no_hardware_export() -> None:
    layer = MaxPooling2d(kernel_size=2)

    with pytest.raises(NotImplementedError):
        layer.create_design("maxpooling2d")


def test_stride_gives_overlapping_windows() -> None:
    layer = MaxPooling2d(kernel_size=2, stride=1)
    x = torch.tensor([[[[1.0, 5.0, 2.0], [3.0, 4.0, 0.0]]]])

    assert layer(x).tolist() == [[[[5.0, 5.0]]]]
