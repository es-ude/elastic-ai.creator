import pytest
import torch

from elasticai.creator.base_modules.avgpool1d import AvgPool1d, MathOperations


class FloorOperations(MathOperations):
    def quantize_truncate(self, a: torch.Tensor) -> torch.Tensor:
        return torch.floor(a)


def test_average_is_passed_to_quantize_truncate() -> None:
    layer = AvgPool1d(operations=FloorOperations(), in_features=4, num_channels=2)
    x = torch.tensor([[[1.0, 2.0, 4.0, 4.0], [-1.0, -2.0, -4.0, -4.0]]])

    actual = layer(x)

    assert actual.dtype == torch.float32
    assert actual.tolist() == [[[2.0], [-3.0]]]


def test_rejects_wrong_input_shape() -> None:
    layer = AvgPool1d(operations=FloorOperations(), in_features=4)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 1, 5))
