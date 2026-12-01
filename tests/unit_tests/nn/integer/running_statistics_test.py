"""Running-statistics updates must not retain the training autograd graph."""

import copy

import pytest
import torch
from torch.nn import functional as F

from elasticai.creator.nn.integer.batchnorm1d.batchnorm1d import BatchNorm1d
from elasticai.creator.nn.integer.MPQ.batchnorm1d.batchnorm1d import (
    BatchNorm1d as MPQBatchNorm1d,
)
from elasticai.creator.nn.integer.pointconv1dbn.pointconv1dbn import PointConv1dBN
from elasticai.creator.nn.integer.sepconv1dbn.pointconv1dbn.pointconv1dbn import (
    PointConv1dBN as SeparablePointConv1dBN,
)


@pytest.fixture(
    params=[
        pytest.param(PointConv1dBN, id="pointconv"),
        pytest.param(SeparablePointConv1dBN, id="separable"),
    ]
)
def pointconv(request, batch_size, length):
    torch.manual_seed(42)
    layer = request.param(
        in_channels=2,
        out_channels=3,
        seq_len=length,
        name="bn",
        quant_bits=8,
        device="cpu",
    )
    return layer, (batch_size, 2, length)


@pytest.fixture
def batchnorm(batch_size, length):
    torch.manual_seed(42)
    layer = BatchNorm1d(
        name="bn",
        norm_dim=3,
        in_features=3,
        out_features=3,
        num_dimensions=length,
        quant_bits=8,
    )
    return layer, (batch_size, length, 3)


@pytest.fixture
def mpq_batchnorm(batch_size, length):
    torch.manual_seed(42)
    layer = MPQBatchNorm1d(
        name="bn",
        norm_dim=3,
        in_features=3,
        out_features=3,
        num_dimensions=length,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
        MPQ_strategy="inheritance",
    )
    layer.set_quant_bits_from_config(
        {f"bn.{key}": 8 for key in ("inputs", "weights", "outputs")}
    )
    return layer, (batch_size, length, 3)


pytestmark = pytest.mark.parametrize("batch_size, length", [(4, 8), (1, 2)])


def test_pointconv_simquant_training_keeps_running_stats_detached(pointconv):
    layer, shape = pointconv
    _check_simquant_training(layer, layer.bn1d, shape)


def test_pointconv_without_simquant_matches_pytorch(pointconv):
    layer, shape = pointconv
    _check_against_pytorch(layer, layer.bn1d, shape, _folded_expected)


def test_batchnorm_simquant_training_keeps_running_stats_detached(batchnorm):
    layer, shape = batchnorm
    _check_simquant_training(layer, layer, shape)


def test_batchnorm_without_simquant_matches_pytorch(batchnorm):
    layer, shape = batchnorm
    _check_against_pytorch(layer, layer, shape, _standalone_expected)


def test_mpq_batchnorm_simquant_training_keeps_running_stats_detached(mpq_batchnorm):
    layer, shape = mpq_batchnorm
    _check_simquant_training(layer, layer, shape)


def test_mpq_batchnorm_without_simquant_matches_pytorch(mpq_batchnorm):
    layer, shape = mpq_batchnorm
    _check_against_pytorch(layer, layer, shape, _standalone_expected)


def _assert_running_stats_detached(bn):
    for buffer in (bn.running_mean, bn.running_var):
        assert buffer.grad_fn is None
        assert not buffer.requires_grad


def _torch_batchnorm(values, bn, running_mean, running_var):
    # PyTorch uses biased variance for normalization and unbiased variance
    # to update the running buffers in place.
    return F.batch_norm(
        values,
        running_mean,
        running_var,
        bn.weight,
        bn.bias,
        training=True,
        momentum=bn.momentum,
        eps=bn.eps,
    )


def _folded_expected(layer, bn, inputs, running_mean, running_var):
    values = F.conv1d(inputs, layer.conv1d.weight, layer.conv1d.bias)
    return _torch_batchnorm(values, bn, running_mean, running_var)


def _standalone_expected(layer, bn, inputs, running_mean, running_var):
    # Standalone layers use [batch, length, channels].
    outputs = _torch_batchnorm(inputs.transpose(1, 2), bn, running_mean, running_var)
    return outputs.transpose(1, 2)


def _check_simquant_training(layer, bn, shape):
    layer.train()
    for _ in range(2):
        layer.zero_grad(set_to_none=True)
        inputs = torch.randn(
            shape, dtype=next(layer.parameters()).dtype, requires_grad=True
        )
        outputs = layer(inputs, given_inputs_QParams=None, enable_simquant=True)

        _assert_running_stats_detached(bn)
        outputs.square().mean().backward()
        for tensor in (inputs, *layer.parameters()):
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()
        copy.deepcopy(layer)


def _check_against_pytorch(layer, bn, shape, reference):
    # Avoid float32 cancellation when comparing near-zero gradients.
    layer.double().train()
    for _ in range(2):
        layer.zero_grad(set_to_none=True)
        inputs = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        reference_mean = bn.running_mean.clone()
        reference_var = bn.running_var.clone()
        outputs = layer(inputs, given_inputs_QParams=None, enable_simquant=False)
        expected = reference(layer, bn, inputs, reference_mean, reference_var)

        _assert_running_stats_detached(bn)
        torch.testing.assert_close(outputs, expected)
        torch.testing.assert_close(bn.running_mean, reference_mean)
        torch.testing.assert_close(bn.running_var, reference_var)
        variables = (inputs, *layer.parameters())
        actual_grads = torch.autograd.grad(
            outputs.square().mean(), variables, retain_graph=True
        )
        expected_grads = torch.autograd.grad(expected.square().mean(), variables)
        for actual, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, expected_grad, atol=1e-6, rtol=1e-4)
        copy.deepcopy(layer)
