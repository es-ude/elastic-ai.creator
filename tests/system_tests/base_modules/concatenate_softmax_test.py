import torch

from elasticai.creator.base_modules.concatenate import Concatenate
from elasticai.creator.base_modules.softmax import Softmax


def test_concatenate_joins_along_last_dimension_by_default() -> None:
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[3.0]])

    assert Concatenate()(a, b).tolist() == [[1.0, 2.0, 3.0]]


def test_concatenate_along_given_dimension() -> None:
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[3.0, 4.0]])

    assert Concatenate(dim=0)(a, b).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_softmax_sums_to_one_over_last_dimension_by_default() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])

    actual = Softmax()(x)

    torch.testing.assert_close(actual.sum(dim=-1), torch.ones(2))
    torch.testing.assert_close(actual[1], torch.full((3,), 1 / 3))


def test_softmax_over_given_dimension() -> None:
    x = torch.tensor([[1.0, 2.0], [1.0, 2.0]])

    actual = Softmax(dim=0)(x)

    torch.testing.assert_close(actual.sum(dim=0), torch.ones(2))
