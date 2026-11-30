import torch

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator_plugins.quantized_grads.fixed_point.quantize_to_fixed_point import (
    _clamp,
    _round_to_fixed_point_hte,
    fxp_params_as_tensors,
    quantize_to_fxp_hte,
)


def test_round_determinstic_to_fixed_point():
    resolution, _, _ = fxp_params_as_tensors(FxpParams(total_bits=8, frac_bits=2))
    x = torch.arange(-2, 2.1, step=0.1, dtype=torch.float32)

    actual = _round_to_fixed_point_hte(x, resolution)
    expected = torch.Tensor(
        [
            -2.0,
            -2.0,
            -1.75,
            -1.75,
            -1.5,
            -1.5,
            -1.5,
            -1.25,
            -1.25,
            -1.0,
            -1.0,
            -1.0,
            -0.75,
            -0.75,
            -0.5,
            -0.5,
            -0.5,
            -0.25,
            -0.25,
            -0.0,
            0.0,
            0.0,
            0.25,
            0.25,
            0.5,
            0.5,
            0.5,
            0.75,
            0.75,
            1.0,
            1.0,
            1.0,
            1.25,
            1.25,
            1.5,
            1.5,
            1.5,
            1.75,
            1.75,
            2.0,
            2.0,
        ]
    )
    assert torch.equal(actual, expected)


def test_clamp_to_fixed_point():
    _, minimum, maximum = fxp_params_as_tensors(FxpParams(total_bits=4, frac_bits=2))
    x = torch.arange(-3, 4, dtype=torch.float32)

    actual = _clamp(
        number=x,
        minimum_as_rational=minimum,
        maximum_as_rational=maximum,
    )
    expected = torch.Tensor([-2.0, -2.0, -1.0, 0.0, 1.0, 1.75, 1.75])
    assert torch.equal(actual, expected)


def test_quantize_determinstic_to_fixed_point():
    resolution, minimum, maximum = fxp_params_as_tensors(
        FxpParams(total_bits=4, frac_bits=2)
    )
    x = torch.arange(-3, 3.1, step=0.33, dtype=torch.float32)
    actual = quantize_to_fxp_hte(
        number=x,
        resolution_per_int=resolution,
        minimum_as_rational=minimum,
        maximum_as_rational=maximum,
    )
    expected = torch.Tensor(
        [
            -2.0,
            -2.0,
            -2.0,
            -2.0,
            -1.75,
            -1.25,
            -1.0,
            -0.75,
            -0.25,
            -0.0,
            0.25,
            0.75,
            1.0,
            1.25,
            1.5,
            1.75,
            1.75,
            1.75,
            1.75,
        ]
    )
    assert torch.equal(actual, expected)
