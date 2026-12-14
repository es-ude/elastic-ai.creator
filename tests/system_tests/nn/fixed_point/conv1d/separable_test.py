from pathlib import Path

import pytest
import torch

from elasticai.creator.file_generation.in_memory_path import InMemoryPath
from elasticai.creator.nn.fixed_point import (
    BatchNormedConv1d,
    BatchNormedDepthwiseSeparableConv1d,
    BatchNormedPointwiseConv1d,
    DepthwiseSeparableConv1d,
    PointwiseConv1d,
)
from elasticai.creator.nn.fixed_point.conv1d.design import (
    DepthwiseSeparableConv1dDesign,
    PointwiseConv1dDesign,
)
from elasticai.creator_plugins.conv1d.utils import (
    build_pointwise_parameter_memory,
    build_separable_parameter_memory,
    pointwise_weights_in_hardware_order,
    separable_weights_in_hardware_order,
)


def separable_design() -> DepthwiseSeparableConv1dDesign:
    return DepthwiseSeparableConv1dDesign(
        name="dw",
        total_bits=8,
        frac_bits=4,
        in_channels=3,
        out_channels=2,
        signal_length=7,
        kernel_size=3,
        depthwise_weights=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        depthwise_bias=[-1, -2, -3],
        pointwise_weights=[[10, 11, 12], [13, 14, 15]],
        pointwise_bias=[20, 21],
        stride=2,
    )


def pointwise_design() -> PointwiseConv1dDesign:
    return PointwiseConv1dDesign(
        name="pw",
        total_bits=8,
        frac_bits=4,
        in_channels=3,
        out_channels=2,
        signal_length=5,
        weights=[[1, 2, 3], [4, 5, 6]],
        bias=[7, 8],
    )


def test_weights_of_both_phases_are_padded_and_in_hardware_order() -> None:
    weights = separable_weights_in_hardware_order(
        [[1, 2, 3], [4, 5, 6]], [[10, 11], [12, 13], [14, 15]], num_mult=2
    )

    assert weights == [6, 5, 4, 0, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10]


def test_pointwise_weights_are_padded_and_in_hardware_order() -> None:
    assert pointwise_weights_in_hardware_order([[1, 2, 3], [4, 5, 6]], 2) == [
        6, 5, 4, 0, 3, 2, 1, 0,
    ]  # fmt: skip


def test_bram_words_hold_the_padded_weights_and_then_the_bias() -> None:
    words = build_separable_parameter_memory(
        depthwise=[[1, 2, 3], [4, 5, 6]],
        depthwise_bias=[-1, -2],
        pointwise=[[10, 11], [12, 13], [14, 15]],
        pointwise_bias=[20, 21, 22],
        bitwidth=8,
        num_mult=2,
    )

    assert len(words) == 7 + 5
    assert words[0] == (5 << 8) | 6
    assert words[1] == 4
    assert words[7:] == [254, 255, 22, 21, 20]


def test_pointwise_bram_words_hold_the_weights_and_then_the_bias() -> None:
    words = build_pointwise_parameter_memory(
        [[1, 2, 3], [4, 5, 6]], [7, 8], bitwidth=8, num_mult=2
    )

    assert words == [(5 << 8) | 6, 4, (2 << 8) | 3, 1, 8, 7]


@pytest.mark.parametrize("use_bram, module", [(False, "array"), (True, "bram")])
@pytest.mark.parametrize("num_mult", [1, 2, 4])
def test_separable_export_uses_the_separable_module(
    tmp_path: Path, use_bram: bool, module: str, num_mult: int
) -> None:
    separable_design().save_to(
        tmp_path, take_vhdl=False, num_mult=num_mult, use_bram=use_bram
    )

    text = (tmp_path / f"dwsep_conv1d_{module}_dw.v").read_text()
    assert f"NUM_MULT = {num_mult}," in text
    assert "STRIDE = 2," in text
    assert "GROUPS" not in text


@pytest.mark.parametrize("use_bram, module", [(False, "array"), (True, "bram")])
@pytest.mark.parametrize("num_mult", [1, 2, 4])
def test_pointwise_export_uses_the_pointwise_module(
    tmp_path: Path, use_bram: bool, module: str, num_mult: int
) -> None:
    pointwise_design().save_to(
        tmp_path, take_vhdl=False, num_mult=num_mult, use_bram=use_bram
    )

    text = (tmp_path / f"pointwise_conv1d_{module}_pw.v").read_text()
    assert f"NUM_MULT = {num_mult}," in text
    assert "KERNEL_SIZE" not in text


def test_output_size_of_the_separable_design_follows_the_stride() -> None:
    design = separable_design()

    assert design.output_signal_length == 3
    assert design.out_feature_num == 6

    design.fuse_pooling(1, 2, 1)
    assert design.out_feature_num == 4


@pytest.mark.parametrize("design", [separable_design(), pointwise_design()])
def test_vhdl_export_is_not_available(
    design: DepthwiseSeparableConv1dDesign | PointwiseConv1dDesign,
) -> None:
    with pytest.raises(NotImplementedError, match="VHDL"):
        design.save_to(InMemoryPath("x", parent=None))


def test_separable_layer_chains_depthwise_and_pointwise_convolution() -> None:
    torch.manual_seed(0)
    layer = DepthwiseSeparableConv1d(
        total_bits=8, frac_bits=4, in_channels=3, out_channels=5, kernel_size=3
    )
    x = torch.rand(2, 3, 9) - 0.5

    expected = layer.pointwise(layer.depthwise(x))

    assert torch.equal(layer(x), expected)
    assert layer(x).shape == (2, 5, 7)


def test_separable_layer_gives_the_integers_of_its_parameters_to_the_design() -> None:
    torch.manual_seed(0)
    layer = DepthwiseSeparableConv1d(
        total_bits=8,
        frac_bits=4,
        in_channels=3,
        out_channels=2,
        kernel_size=3,
        stride=2,
    )
    layer(torch.zeros(1, 3, 9))

    design = layer.create_design("dw")

    assert design.in_channels == 3
    assert design.out_channels == 2
    assert design.stride == 2
    assert design.output_signal_length == 4
    assert [len(kernel) for kernel in design._depthwise_weights] == [3, 3, 3]
    assert all(isinstance(w, int) for k in design._depthwise_weights for w in k)
    assert len(design._depthwise_bias) == 3
    assert [len(row) for row in design._pointwise_weights] == [3, 3]


def test_separable_layer_needs_a_forward_pass_before_the_design() -> None:
    layer = DepthwiseSeparableConv1d(
        total_bits=8, frac_bits=4, in_channels=3, out_channels=2, kernel_size=3
    )

    with pytest.raises(RuntimeError, match="forward pass"):
        layer.create_design("dw")


def test_pointwise_layer_has_a_kernel_of_size_one() -> None:
    layer = PointwiseConv1d(total_bits=8, frac_bits=4, in_channels=3, out_channels=2)

    assert layer.kernel_size == (1,)
    assert layer(torch.zeros(1, 3, 6)).shape == (1, 2, 6)
    design = layer.create_design("pw")
    assert isinstance(design, PointwiseConv1dDesign)
    assert design.out_feature_num == 12


def test_batch_normed_pointwise_layer_folds_the_normalization() -> None:
    torch.manual_seed(1)
    layer = BatchNormedPointwiseConv1d(
        total_bits=12, frac_bits=6, in_channels=3, out_channels=2
    )
    reference = BatchNormedConv1d(
        total_bits=12, frac_bits=6, in_channels=3, out_channels=2, kernel_size=1
    )
    reference.load_state_dict(layer.state_dict())
    layer.eval()
    reference.eval()
    x = torch.rand(2, 3, 5) - 0.5

    assert torch.equal(layer(x), reference(x))
    design = layer.create_design("pw")
    assert isinstance(design, PointwiseConv1dDesign)
    weights, bias = reference.get_params_quant()
    assert design._bias == bias
    assert design._pointwise_weights == [[w[0] for w in row] for row in weights]


def test_batch_normed_separable_layer_folds_into_the_pointwise_convolution() -> None:
    torch.manual_seed(2)
    layer = BatchNormedDepthwiseSeparableConv1d(
        total_bits=12, frac_bits=6, in_channels=3, out_channels=2, kernel_size=2
    )
    layer.eval()
    x = torch.rand(2, 3, 6) - 0.5
    layer(x)

    design = layer.create_design("dw")

    assert isinstance(design, DepthwiseSeparableConv1dDesign)
    assert design.out_channels == 2
    assert design.output_signal_length == 5


def test_batch_normed_convolution_takes_groups() -> None:
    layer = BatchNormedConv1d(
        total_bits=8,
        frac_bits=4,
        in_channels=4,
        out_channels=6,
        kernel_size=2,
        groups=2,
    )
    layer.eval()

    assert layer(torch.zeros(1, 4, 5)).shape == (1, 6, 4)
    assert layer.create_design("c").groups == 2
