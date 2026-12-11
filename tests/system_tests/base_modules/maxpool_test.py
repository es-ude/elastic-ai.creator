import pytest
import torch

from elasticai.creator.base_modules.maxpool1d import MaxPool1d
from elasticai.creator.base_modules.maxpool2d import MaxPool2d


def test_maxpool1d_uses_kernel_size_as_default_stride() -> None:
    x = torch.tensor([[[1.0, 3.0, 2.0, 5.0, 4.0]]])

    layer = MaxPool1d(kernel_size=2)

    assert layer(x).tolist() == [[[3.0, 5.0]]]


def test_maxpool1d_with_stride() -> None:
    x = torch.tensor([[[1.0, 3.0, 2.0, 5.0, 4.0]]])

    layer = MaxPool1d(kernel_size=2, stride=1)

    assert layer(x).tolist() == [[[3.0, 3.0, 5.0, 5.0]]]


def test_maxpool1d_rejects_input_without_batch_dimension() -> None:
    with pytest.raises(ValueError):
        MaxPool1d(kernel_size=2)(torch.zeros(1, 4))


def test_maxpool1d_takes_the_size_from_the_input() -> None:
    layer = MaxPool1d(kernel_size=2)

    layer(torch.zeros(3, 2, 6))

    assert (layer.num_channels, layer.in_features) == (2, 6)


def test_maxpool2d() -> None:
    x = torch.tensor([[[[1.0, 5.0, 2.0, 0.0], [3.0, 4.0, -1.0, 7.0]]]])

    layer = MaxPool2d(kernel_size=2)

    assert layer(x).tolist() == [[[[5.0, 7.0]]]]


def test_maxpool2d_rejects_input_without_batch_dimension() -> None:
    with pytest.raises(ValueError):
        MaxPool2d(kernel_size=2)(torch.zeros(1, 4, 2))


def test_maxpool2d_takes_the_size_from_the_input() -> None:
    layer = MaxPool2d(kernel_size=2)

    layer(torch.zeros(1, 3, 4, 2))

    assert (layer.num_channels, layer.in_features) == (3, (4, 2))
