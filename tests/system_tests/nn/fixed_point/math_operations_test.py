import pytest
import torch

from elasticai.creator.arithmetic import (
    FxpArithmetic,
    FxpParams,
)
from elasticai.creator.nn.fixed_point.math_operations import MathOperations
from tests.tensor_test_case import TensorTestCase


class FixedPointMathOperationsTest(TensorTestCase):
    def setUp(self) -> None:
        self.operations = MathOperations(
            config=FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
        )

    def test_add(self) -> None:
        a = torch.tensor([-0.25, 0.5, 1.0])
        b = torch.tensor([-1.5, 1.0, 1.5])
        actual = self.operations.add(a, b)
        expected = [-1.75, 1.5, 2.5]
        self.assertTensorEqual(expected, actual)

    def test_matmul(self) -> None:
        a = torch.tensor([[-2.0, -1.75, -1.5], [-0.25, 0.0, 0.25], [1.25, 1.5, 1.75]])
        b = torch.tensor([[-0.25], [0.5], [0.25]])
        actual = self.operations.matmul(a, b)
        expected = [[-0.75], [0.125], [0.875]]
        self.assertTensorEqual(expected, actual)

    def test_mul(self) -> None:
        a = torch.tensor([-0.5, 1.5, 0.5])
        b = torch.tensor([0.5, 1.5, 1.0])
        actual = self.operations.mul(a, b)
        expected = [-0.25, 2.25, 0.5]
        self.assertTensorEqual(expected, actual)

    def test_quantize_clamps_minus5_to_minus2(self) -> None:
        a = torch.tensor([-5.0])
        actual = self.operations.quantize(a)
        expected = [-2.0]
        self.assertTensorEqual(expected, actual)

    def test_quantize_rounds_1_1_to_1_0(self) -> None:
        a = torch.tensor([1.1])
        actual = self.operations.quantize(a)
        expected = [1.0]
        self.assertTensorEqual(expected, actual)

    def test_round(self) -> None:
        a = torch.tensor([-0.5, 1.5, 0.5, 0.65])
        actual = self.operations.round(a)
        expected = [-0.5, 1.5, 0.5, 0.75]
        self.assertTensorEqual(expected, actual)

    def test_quantize(self) -> None:
        a = torch.tensor([-0.5, 1.5, 0.5, 0.65])
        actual = self.operations.quantize(a)
        expected = [-0.5, 1.5, 0.5, 0.75]
        self.assertTensorEqual(expected, actual)


@pytest.fixture
def operations() -> MathOperations:
    return MathOperations(
        config=FxpArithmetic(FxpParams(total_bits=4, frac_bits=2, signed=True))
    )


@pytest.fixture
def seeded_rng():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        yield


@pytest.mark.usefixtures("seeded_rng")
def test_quantize_stochastic_keeps_values_on_the_grid(
    operations: MathOperations,
) -> None:
    a = (torch.arange(-8, 8) * 0.25).repeat(10_000)
    assert torch.equal(operations.quantize(a, strength=1.0), a)


@pytest.mark.usefixtures("seeded_rng")
@pytest.mark.parametrize("lower", [-2.0, -0.25, 0.0, 1.5])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_quantize_stochastic_rounds_up_with_probability_of_the_fraction(
    operations: MathOperations, lower: float, fraction: float
) -> None:
    a = torch.full((100_000,), lower + fraction * 0.25)
    actual = operations.quantize(a, strength=1.0)
    assert actual.unique().tolist() == [lower, lower + 0.25]
    share_rounded_up = (actual > lower).float().mean().item()
    assert share_rounded_up == pytest.approx(fraction, abs=0.01)


@pytest.mark.usefixtures("seeded_rng")
@pytest.mark.parametrize(
    "value, expected",
    [(-5.0, -2.0), (-2.1, -2.0), (1.8, 1.75), (2.0, 1.75), (5.0, 1.75)],
)
def test_quantize_stochastic_saturates(
    operations: MathOperations, value: float, expected: float
) -> None:
    actual = operations.quantize(torch.full((1_000,), value), strength=1.0)
    assert torch.equal(actual, torch.full((1_000,), expected))


@pytest.mark.usefixtures("seeded_rng")
def test_quantize_stochastic_draws_anew_for_every_call(
    operations: MathOperations,
) -> None:
    a = torch.full((1_000,), 0.125)
    first = operations.quantize(a, strength=1.0)
    second = operations.quantize(a, strength=1.0)
    assert not torch.equal(first, second)


@pytest.mark.usefixtures("seeded_rng")
def test_quantize_stochastic_is_reproducible_with_a_seed(
    operations: MathOperations,
) -> None:
    a = torch.full((1_000,), 0.125)
    torch.manual_seed(1)
    first = operations.quantize(a, strength=1.0)
    torch.manual_seed(1)
    second = operations.quantize(a, strength=1.0)
    assert torch.equal(first, second)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quantize_stochastic_keeps_the_dtype(
    operations: MathOperations, dtype: torch.dtype
) -> None:
    a = torch.tensor([-0.3, 0.1, 1.2], dtype=dtype)
    assert operations.quantize(a, strength=1.0).dtype == dtype


def test_quantize_stochastic_passes_the_gradient_inside_the_range(
    operations: MathOperations,
) -> None:
    a = torch.tensor([-3.0, -1.1, 0.1, 1.6, 3.0], requires_grad=True)
    operations.quantize(a, strength=1.0).sum().backward()
    assert a.grad is not None
    assert a.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]
