import pytest
import torch

from elasticai.creator.base_modules.avgpool1d import AvgPool1d, MathOperations


class FloorOperations(MathOperations):
    def quantize_truncate(self, a: torch.Tensor) -> torch.Tensor:
        return torch.floor(a)


def test_average_is_passed_to_quantize_truncate() -> None:
    layer = AvgPool1d(mathops=FloorOperations())
    x = torch.tensor([[[1.0, 2.0, 4.0, 4.0], [-1.0, -2.0, -4.0, -4.0]]])

    actual = layer(x)

    assert actual.dtype == torch.float32
    assert actual.tolist() == [[[2.0], [-3.0]]]


def test_windows_do_not_overlap_and_the_rest_is_ignored() -> None:
    layer = AvgPool1d(mathops=FloorOperations(), kernel_size=2)
    x = torch.tensor([[[1.0, 2.0, 4.0, 4.0, 100.0]]])

    assert layer(x).tolist() == [[[1.0, 4.0]]]


def test_stride_gives_overlapping_windows_without_padding() -> None:
    layer = AvgPool1d(mathops=FloorOperations(), kernel_size=2, stride=1)
    x = torch.tensor([[[1.0, 3.0, 5.0, 9.0]]])

    assert layer(x).tolist() == [[[2.0, 4.0, 7.0]]]


def test_rejects_stride_below_one() -> None:
    layer = AvgPool1d(mathops=FloorOperations(), kernel_size=2, stride=0)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 1, 5))


def test_rejects_kernel_larger_than_the_sequence() -> None:
    layer = AvgPool1d(mathops=FloorOperations(), kernel_size=6)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 1, 5))


def test_rejects_input_without_batch_and_channel_dimension() -> None:
    layer = AvgPool1d(mathops=FloorOperations())

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 5))
