import pytest
import torch

from elasticai.creator.base_modules.argmax import ArgMax
from elasticai.creator.base_modules.flatten import Flatten


def test_flatten_keeps_batch_dimension() -> None:
    x = torch.arange(12).reshape(2, 2, 3)

    layer = Flatten(in_features=3, num_channels=2)

    assert layer(x).tolist() == [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]


def test_flatten_rejects_wrong_input_shape() -> None:
    with pytest.raises(ValueError):
        Flatten(in_features=3, num_channels=2)(torch.zeros(1, 3, 2))


def test_argmax_returns_lowest_index_of_maximum_in_last_dimension() -> None:
    x = torch.tensor([[1.0, 3.0, 3.0], [5.0, 0.0, 2.0]])

    assert ArgMax(in_features=3)(x).tolist() == [1, 0]


def test_argmax_rejects_wrong_number_of_values() -> None:
    with pytest.raises(ValueError):
        ArgMax(in_features=3)(torch.zeros(2, 4))
