from typing import Any, cast

import torch
from torch.nn.functional import conv1d

from elasticai.creator.arithmetic import (
    FxpArithmetic,
    FxpParams,
)
from elasticai.creator.base_modules.conv1d import Conv1d as Conv1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.conv1d.design import Conv1dDesign
from elasticai.creator.nn.fixed_point.math_operations import MathOperations


class BatchNormedConv1d(DesignCreatorModule):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int],
        stride: int | tuple[int] = 1,
        padding: int | tuple[int] = 0,
        bias: bool = True,
        device: Any = None,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        bn_affine: bool = True,
    ) -> None:
        super().__init__()
        self._params = FxpParams(
            total_bits=total_bits, frac_bits=frac_bits, signed=True
        )
        self._config = FxpArithmetic(self._params)
        self._mathops = MathOperations(config=self._config)
        self._signal_length: int | None = None
        self._conv1d = Conv1dBase(
            mathops=self._mathops,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
            device=device,
        )
        self._batch_norm = torch.nn.BatchNorm1d(
            num_features=out_channels,
            eps=bn_eps,
            momentum=bn_momentum,
            affine=bn_affine,
            track_running_stats=True,
            device=device,
        )

    @property
    def conv_weight(self) -> torch.Tensor:
        return self._conv1d.weight

    @property
    def conv_bias(self) -> torch.Tensor:
        return self._conv1d.bias

    @property
    def bn_weight(self) -> torch.Tensor:
        return self._batch_norm.weight

    @property
    def bn_bias(self) -> torch.Tensor:
        return self._batch_norm.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._signal_length = x.shape[-1]
        has_batches = x.dim() == 3
        if not has_batches:
            x = x.view(1, *x.shape)
        if self.training:
            y = self._mathops.quantize(self._batch_norm(self._conv1d(x)))
        else:
            y = self._forward_as_hardware(x)
        if not has_batches:
            y = y.squeeze(dim=0)
        return y

    def _forward_as_hardware(self, x: torch.Tensor) -> torch.Tensor:
        weights, bias = self._get_folded_params()
        device = torch.device("cpu") if x.device.type == "mps" else x.device
        y = conv1d(
            input=x.to(device).double(),
            weight=weights.to(device).double(),
            bias=bias.to(device).double(),
            stride=self._conv1d.stride,
            padding=self._conv1d.padding,
        )
        return self._mathops.quantize(y).to(device=x.device, dtype=x.dtype)

    def _get_folded_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        bn_mean = cast(torch.Tensor, self._batch_norm.running_mean)
        bn_variance = cast(torch.Tensor, self._batch_norm.running_var)
        bn_epsilon = self._batch_norm.eps

        conv_weight = self._conv1d.weight
        conv_bias = (
            torch.zeros_like(bn_mean)
            if self._conv1d.bias is None
            else self._conv1d.bias
        )

        std = torch.sqrt(bn_variance + bn_epsilon)
        weights = conv_weight / std[:, None, None]
        bias = (conv_bias - bn_mean) / std
        if self._batch_norm.affine:
            weights = self._batch_norm.weight[:, None, None] * weights
            bias = self._batch_norm.weight * bias + self._batch_norm.bias
        return self._mathops.quantize(weights), self._mathops.quantize(bias)

    def get_params(self) -> tuple[list[list[list[float]]], list[float]]:
        weights, bias = self._get_folded_params()
        return weights.tolist(), bias.tolist()

    def get_params_quant(self) -> tuple[list[list[list[int]]], list[int]]:
        weights, bias = self.get_params()
        q_weights = [
            [[self._config.cut_as_integer(w) for w in kernel] for kernel in channel]
            for channel in weights
        ]
        q_bias = [self._config.cut_as_integer(b) for b in bias]
        return q_weights, q_bias

    def create_design(self, name: str) -> Conv1dDesign:
        def flatten_tuple(x: int | tuple[int, ...]) -> int:
            return x[0] if isinstance(x, tuple) else x

        if self._conv1d.padding not in ((0,), "valid"):
            raise NotImplementedError(
                f"The hardware does not support padding, got {self._conv1d.padding}"
            )
        if self._signal_length is None:
            raise RuntimeError(
                "The length of the input signal is unknown, run one forward pass first"
            )
        weights, bias = self.get_params_quant()

        return Conv1dDesign(
            name=name,
            total_bits=self._config.total_bits,
            frac_bits=self._config.frac_bits,
            in_channels=self._conv1d.in_channels,
            out_channels=self._conv1d.out_channels,
            signal_length=self._signal_length,
            kernel_size=flatten_tuple(self._conv1d.kernel_size),
            weights=weights,
            bias=bias,
            stride=flatten_tuple(self._conv1d.stride),
        )
