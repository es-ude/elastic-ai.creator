import pytest
import torch

from elasticai.creator.nn.fixed_point import (
    BatchNormedConv1d,
    BatchNormedDepthwiseSeparableConv1d,
    BatchNormedLinear,
    BatchNormedPointwiseConv1d,
)


def linear() -> torch.nn.Module:
    return BatchNormedLinear(total_bits=8, frac_bits=4, in_features=4, out_features=2)


def conv1d() -> torch.nn.Module:
    return BatchNormedConv1d(
        total_bits=8, frac_bits=4, in_channels=2, out_channels=3, kernel_size=2
    )


def pointwise_conv1d() -> torch.nn.Module:
    return BatchNormedPointwiseConv1d(
        total_bits=8, frac_bits=4, in_channels=2, out_channels=3
    )


def separable_conv1d() -> torch.nn.Module:
    return BatchNormedDepthwiseSeparableConv1d(
        total_bits=8, frac_bits=4, in_channels=2, out_channels=3, kernel_size=2
    )


def test_linear_rejects_three_dimensional_input() -> None:
    layer = linear()

    with pytest.raises(ValueError, match="Flatten1d"):
        layer(torch.zeros(3, 1, 4))


@pytest.mark.parametrize("shape", [(4,), (3, 4)])
def test_linear_accepts_one_and_two_dimensional_input(shape: tuple[int, ...]) -> None:
    layer = linear().eval()

    assert layer(torch.zeros(*shape)).shape == (*shape[:-1], 2)


@pytest.mark.parametrize(
    "create", [conv1d, pointwise_conv1d, separable_conv1d], ids=lambda f: f.__name__
)
@pytest.mark.parametrize("shape", [(2,), (3, 1, 2, 6)])
def test_conv1d_layers_reject_other_shapes_than_two_or_three_dimensions(
    create, shape: tuple[int, ...]
) -> None:
    layer = create()

    with pytest.raises(ValueError, match="channels, length"):
        layer(torch.zeros(*shape))


@pytest.mark.parametrize(
    "create", [conv1d, pointwise_conv1d, separable_conv1d], ids=lambda f: f.__name__
)
@pytest.mark.parametrize("shape", [(2, 6), (3, 2, 6)])
def test_conv1d_layers_accept_two_and_three_dimensional_input(
    create, shape: tuple[int, ...]
) -> None:
    layer = create().eval()

    assert layer(torch.zeros(*shape)).dim() == len(shape)
