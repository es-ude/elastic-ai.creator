import pytest
import torch

from elasticai.creator.base_modules.maxpool1d import MaxPool1d
from elasticai.creator.base_modules.maxpool2d import MaxPool2d


def test_maxpool1d_uses_kernel_size_as_default_stride() -> None:
    x = torch.tensor([[[1.0, 3.0, 2.0, 5.0, 4.0]]])

    layer = MaxPool1d(in_features=5, kernel_size=2)

    assert layer(x).tolist() == [[[3.0, 5.0]]]


def test_maxpool1d_with_stride() -> None:
    x = torch.tensor([[[1.0, 3.0, 2.0, 5.0, 4.0]]])

    layer = MaxPool1d(in_features=5, kernel_size=2, stride=1)

    assert layer(x).tolist() == [[[3.0, 3.0, 5.0, 5.0]]]


def test_maxpool1d_rejects_wrong_input_shape() -> None:
    with pytest.raises(ValueError):
        MaxPool1d(in_features=5, kernel_size=2)(torch.zeros(1, 1, 4))


def test_maxpool2d() -> None:
    x = torch.tensor([[[[1.0, 5.0, 2.0, 0.0], [3.0, 4.0, -1.0, 7.0]]]])

    layer = MaxPool2d(in_features=(2, 4), kernel_size=2)

    assert layer(x).tolist() == [[[[5.0, 7.0]]]]


def test_maxpool2d_rejects_wrong_input_shape() -> None:
    with pytest.raises(ValueError):
        MaxPool2d(in_features=(2, 4), kernel_size=2)(torch.zeros(1, 1, 4, 2))
