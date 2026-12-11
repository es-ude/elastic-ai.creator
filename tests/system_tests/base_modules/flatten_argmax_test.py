import pytest
import torch

from elasticai.creator.base_modules.argmax import ArgMax
from elasticai.creator.base_modules.flatten1d import Flatten1d
from elasticai.creator.base_modules.flatten2d import Flatten2d


def test_flatten_keeps_batch_dimension() -> None:
    x = torch.arange(12).reshape(2, 2, 3)

    layer = Flatten1d()

    assert layer(x).tolist() == [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]


def test_flatten_rejects_input_without_batch_dimension() -> None:
    with pytest.raises(ValueError):
        Flatten1d()(torch.zeros(3, 2))


def test_flatten_takes_the_size_from_the_input() -> None:
    layer = Flatten1d()

    layer(torch.zeros(4, 2, 3))

    assert (layer.num_channels, layer.in_features) == (2, 3)


def test_flatten2d_joins_channels_height_and_width() -> None:
    x = torch.arange(24).reshape(2, 3, 2, 2)

    layer = Flatten2d()

    assert layer(x).shape == (2, 12)
    assert (layer.num_channels, layer.height, layer.width) == (3, 2, 2)


def test_flatten2d_rejects_3d_input() -> None:
    with pytest.raises(ValueError):
        Flatten2d()(torch.zeros(2, 3, 4))


def test_argmax_returns_lowest_index_of_maximum_in_last_dimension() -> None:
    x = torch.tensor([[1.0, 3.0, 3.0], [5.0, 0.0, 2.0]])

    assert ArgMax()(x).tolist() == [1, 0]


def test_argmax_rejects_scalar() -> None:
    with pytest.raises(ValueError):
        ArgMax()(torch.tensor(1.0))


def test_argmax_takes_the_number_of_values_from_the_input() -> None:
    layer = ArgMax()

    layer(torch.zeros(2, 4))

    assert layer.in_features == 4
