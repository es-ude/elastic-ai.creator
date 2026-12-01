import torch
from torch.nn.functional import conv2d

from elasticai.creator.base_modules.conv2d import Conv2d, MathOperations


class PlainOperations(MathOperations):
    def quantize(self, a: torch.Tensor) -> torch.Tensor:
        return a


class AddOneOperations(PlainOperations):
    def quantize(self, a: torch.Tensor) -> torch.Tensor:
        return a + 1


def test_matches_torch_convolution_without_quantization() -> None:
    layer = Conv2d(
        operations=PlainOperations(),
        in_channels=2,
        out_channels=3,
        kernel_size=(2, 3),
        stride=(1, 2),
        padding=1,
    )
    x = torch.randn(4, 2, 5, 6)

    expected = conv2d(x, layer.weight, layer.bias, stride=(1, 2), padding=1)

    torch.testing.assert_close(layer(x), expected)


def test_quantizes_weight_bias_and_output() -> None:
    layer = Conv2d(
        operations=AddOneOperations(), in_channels=1, out_channels=1, kernel_size=2
    )
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)

    actual = layer(torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]))

    assert actual.tolist() == [[[[12.0]]]]
