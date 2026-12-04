import pytest

from elasticai.creator.nn.fixed_point import AvgPooling1d


@pytest.mark.parametrize("total_bits", [2, 4, 8, 12])
@pytest.mark.parametrize("num_inputs", [1, 2, 3, 5, 7, 8, 10, 100, 1000])
def test_design_scaling_is_exact(total_bits: int, num_inputs: int):
    """The hardware parameters of the layer give floor(sum / num_inputs).

    The result is monotonic in the sum, so it is sufficient to check the
    smallest and the largest sum which belong to each possible result.
    """
    design = AvgPooling1d(
        total_bits=total_bits, frac_bits=0, in_features=num_inputs
    ).create_design("1")
    scaling = design.get_scaling()
    limit = 2 ** (total_bits - 1)
    for result in range(-limit, limit):
        smallest = result * num_inputs
        largest = min(smallest + num_inputs - 1, (limit - 1) * num_inputs)
        for total in (smallest, largest):
            shifted = (total - num_inputs * scaling["Z_X"]) * scaling["M_Q"]
            actual = (shifted >> scaling["M_Q_SHIFT"]) + scaling["Z_Y"]
            assert actual == result, f"sum: {total}"


def test_wide_input_fits_the_limits_of_the_generator():
    """29 bit with three inputs needed M_Q above 2^31 - 2 with the former shift."""
    total_bits, num_inputs = 29, 3
    design = AvgPooling1d(
        total_bits=total_bits, frac_bits=0, in_features=num_inputs
    ).create_design("1")
    scaling = design.get_scaling()
    assert 0 <= scaling["M_Q"] <= 2**31 - 2
    assert 0 <= scaling["M_Q_SHIFT"] <= 62
    limit = 2 ** (total_bits - 1)
    results = [*range(-limit, -limit + 1000), *range(limit - 1000, limit)]
    for result in results:
        smallest = result * num_inputs
        largest = min(smallest + num_inputs - 1, (limit - 1) * num_inputs)
        for total in (smallest, largest):
            shifted = (total - num_inputs * scaling["Z_X"]) * scaling["M_Q"]
            actual = (shifted >> scaling["M_Q_SHIFT"]) + scaling["Z_Y"]
            assert actual == result, f"sum: {total}"
