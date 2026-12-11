import pytest
import torch

from elasticai.creator.nn.fixed_point import MaxPooling1d


def test_stride_defaults_to_the_kernel_size() -> None:
    layer = MaxPooling1d(total_bits=8, kernel_size=2)
    x = torch.tensor([[[1.0, 5.0, 2.0, 0.0, 9.0]]])

    assert layer(x).tolist() == [[[5.0, 2.0]]]


def test_stride_gives_overlapping_windows() -> None:
    layer = MaxPooling1d(total_bits=8, kernel_size=2, stride=1)
    x = torch.tensor([[[1.0, 5.0, 2.0, 0.0]]])

    assert layer(x).tolist() == [[[5.0, 5.0, 2.0]]]


def test_hardware_rejects_unsupported_arguments() -> None:
    cases = [
        dict(kernel_size=2, padding=1),
        dict(kernel_size=2, dilation=2),
        dict(kernel_size=2, ceil_mode=True),
    ]
    for arguments in cases:
        layer = MaxPooling1d(total_bits=8, **arguments)  # type: ignore[arg-type]
        layer(torch.zeros(1, 1, 5))

        with pytest.raises(NotImplementedError):
            layer.create_design("pool")


def test_rejects_kernel_which_does_not_fit() -> None:
    layer = MaxPooling1d(total_bits=8, kernel_size=6)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 1, 5))


def test_hardware_accepts_overlapping_stride() -> None:
    layer = MaxPooling1d(total_bits=8, kernel_size=3, stride=2)
    layer(torch.zeros(2, 3, 9))

    design = layer.create_design("pool")

    assert design.in_feature_num == 27
    assert design.out_feature_num == 12
