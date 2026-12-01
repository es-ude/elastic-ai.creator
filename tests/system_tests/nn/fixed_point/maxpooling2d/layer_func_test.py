import pytest
import torch

from elasticai.creator.nn.fixed_point import MaxPooling2d


def test_ignores_samples_which_do_not_fill_a_window() -> None:
    layer = MaxPooling2d(in_features=(3, 4), kernel_size=2)
    x = torch.tensor(
        [[[[1.0, 5.0, 2.0, 0.0], [3.0, 4.0, -1.0, 7.0], [9.0, 9.0, 9.0, 9.0]]]]
    )

    assert layer(x).tolist() == [[[[5.0, 7.0]]]]


@pytest.mark.parametrize("kernel_size", [0, 4, (4, 1), (1, 5)])
def test_rejects_kernel_which_does_not_fit(
    kernel_size: int | tuple[int, int],
) -> None:
    with pytest.raises(ValueError):
        MaxPooling2d(in_features=(3, 4), kernel_size=kernel_size)


@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 1, 3, 4), (1, 2, 4, 3)])
def test_rejects_wrong_input_shape(shape: tuple[int, ...]) -> None:
    layer = MaxPooling2d(in_features=(3, 4), kernel_size=2, num_channels=2)

    with pytest.raises(ValueError):
        layer(torch.zeros(shape))


def test_has_no_hardware_export() -> None:
    layer = MaxPooling2d(in_features=4, kernel_size=2)

    with pytest.raises(NotImplementedError):
        layer.create_design("maxpooling2d")
