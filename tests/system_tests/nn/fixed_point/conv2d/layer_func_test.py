import pytest
import torch

from elasticai.creator.nn.fixed_point import Conv2d


def create_conv2d(weight: float) -> Conv2d:
    layer = Conv2d(
        total_bits=8,
        frac_bits=2,
        in_channels=1,
        out_channels=1,
        kernel_size=1,
        bias=False,
    )
    with torch.no_grad():
        layer.weight.fill_(weight)
    return layer


def test_output_is_rounded_half_up() -> None:
    x = torch.tensor([[[[0.5, 0.25], [-0.5, 10.0]]]])

    actual = create_conv2d(0.25)(x)

    assert actual.tolist() == [[[[0.25, 0.0], [0.0, 2.5]]]]


def test_weight_is_quantized() -> None:
    actual = create_conv2d(0.3)(torch.tensor([[[[8.0]]]]))

    assert actual.tolist() == [[[[2.0]]]]


def test_output_is_saturated() -> None:
    actual = create_conv2d(1.0)(torch.tensor([[[[100.0, -100.0]]]]))

    assert actual.tolist() == [[[[31.75, -32.0]]]]


def test_has_no_hardware_export() -> None:
    with pytest.raises(NotImplementedError):
        create_conv2d(1.0).create_design("conv2d")
