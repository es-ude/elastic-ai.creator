from itertools import product

import numpy as np
import pytest

from elasticai.creator_plugins.mac.utils import estimate_bits_oversize


def fits(value: int, width: int) -> bool:
    return -(2 ** (width - 1)) <= value <= 2 ** (width - 1) - 1


@pytest.mark.parametrize(
    "weights, bias, expected",
    [
        # largest possible sum: 32768 does not fit into 16 bits, 32767 does
        ([[-128, -128]], [0], 1),
        ([[-128, -128]], [-1], 0),
        # smallest possible sum: -32768 fits into 16 bits, -32769 does not
        ([[127, 127, 2]], [0], 0),
        ([[127, 127, 2]], [-1], 1),
    ],
)
def test_limits_of_the_accumulator(
    weights: list[list[int]], bias: list[int], expected: int
) -> None:
    actual = estimate_bits_oversize(
        weights, bias, bitwidth=8, bits_scale_bias=0, bits_scale_dout=0
    )
    assert actual == expected


@pytest.mark.parametrize("bits_scale_dout, expected", [(0, 0), (7, 1)])
def test_rounding_needs_space_in_the_accumulator(
    bits_scale_dout: int, expected: int
) -> None:
    actual = estimate_bits_oversize(
        [[-128, -127]],
        [127],
        bitwidth=8,
        bits_scale_bias=0,
        bits_scale_dout=bits_scale_dout,
    )
    assert actual == expected


def test_small_weights_need_less_than_the_worst_case() -> None:
    weights = [[100] * 10 + [0] * 54]
    actual = estimate_bits_oversize(
        weights, [0], bitwidth=8, bits_scale_bias=7, bits_scale_dout=7
    )
    assert actual == 2


def test_weights_with_different_signs_do_not_cancel_out() -> None:
    weights = [[127, -127] * 8]
    actual = estimate_bits_oversize(
        weights, [0], bitwidth=8, bits_scale_bias=0, bits_scale_dout=0
    )
    assert actual == 3


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_largest_neuron_defines_the_result(order: list[int]) -> None:
    neurons = [[1, 1, 1, 1], [127, 127, 127, 127]]
    actual = estimate_bits_oversize(
        [neurons[i] for i in order],
        [0, 0],
        bitwidth=8,
        bits_scale_bias=0,
        bits_scale_dout=0,
    )
    assert actual == 1


@pytest.mark.parametrize(
    "bits_scale_bias, bits_scale_dout, expected",
    [(0, 0, 0), (7, 7, 0), (7, 8, 1), (9, 0, 2)],
)
def test_result_keeps_the_bit_slices_valid(
    bits_scale_bias: int, bits_scale_dout: int, expected: int
) -> None:
    actual = estimate_bits_oversize(
        [[0, 0]],
        [0],
        bitwidth=8,
        bits_scale_bias=bits_scale_bias,
        bits_scale_dout=bits_scale_dout,
    )
    assert actual == expected


@pytest.mark.parametrize("seed", range(20))
def test_is_safe_and_minimal_for_all_inputs(seed: int) -> None:
    bitwidth, size_input, bits_scale = 4, 3, 2
    rng = np.random.default_rng(seed)
    weights = rng.integers(-8, 8, size=(2, size_input)).tolist()
    bias = rng.integers(-8, 8, size=2).tolist()

    oversize = estimate_bits_oversize(
        weights,
        bias,
        bitwidth=bitwidth,
        bits_scale_bias=bits_scale,
        bits_scale_dout=bits_scale,
    )

    round_half = 1 << (bits_scale - 1)
    sums = [
        (offset << bits_scale) + round_half + sum(w * x for w, x in zip(row, data))
        for row, offset in zip(weights, bias)
        for data in product(range(-8, 8), repeat=size_input)
    ]
    width = 2 * bitwidth + oversize
    assert all(fits(value, width) for value in sums)
    if oversize > 0:
        assert not all(fits(value, width - 1) for value in sums)


@pytest.mark.parametrize("size_input", [1, 2, 3, 4, 63, 64, 65])
@pytest.mark.parametrize("weight", [-128, 127])
def test_never_exceeds_the_default_of_linear_array(
    size_input: int, weight: int
) -> None:
    for offset in (-128, 127):
        actual = estimate_bits_oversize(
            [[weight] * size_input],
            [offset],
            bitwidth=8,
            bits_scale_bias=7,
            bits_scale_dout=7,
        )
        # $clog2(SIZE_INPUT + 1)
        assert actual <= size_input.bit_length()


def test_needs_one_bias_per_neuron() -> None:
    with pytest.raises(ValueError):
        estimate_bits_oversize(
            [[1, 2], [3, 4]],
            [0],
            bitwidth=8,
            bits_scale_bias=0,
            bits_scale_dout=0,
        )
