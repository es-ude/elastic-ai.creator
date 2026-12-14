from typing import Any, cast

import torch

from elasticai.creator.arithmetic import (
    FxpArithmetic,
    FxpParams,
)
from elasticai.creator.base_modules.linear import Linear as LinearBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.linear.design import LinearDesign
from elasticai.creator.nn.fixed_point.math_operations import MathOperations


class BatchNormedLinear(DesignCreatorModule, torch.nn.Module):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_features: int,
        out_features: int,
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
        self._linear = LinearBase(
            in_features=in_features,
            out_features=out_features,
            mathops=self._mathops,
            bias=bias,
            device=device,
        )
        self._batch_norm = torch.nn.BatchNorm1d(
            num_features=out_features,
            eps=bn_eps,
            momentum=bn_momentum,
            affine=bn_affine,
            track_running_stats=True,
            device=device,
        )

    @property
    def lin_weight(self) -> torch.Tensor:
        return self._linear.weight

    @property
    def lin_bias(self) -> torch.Tensor:
        return self._linear.bias

    @property
    def bn_weight(self) -> torch.Tensor:
        return self._batch_norm.weight

    @property
    def bn_bias(self) -> torch.Tensor:
        return self._batch_norm.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() not in (1, 2):
            raise ValueError(
                f"BatchNormedLinear expects an input of shape (features,) or (batch, features), "
                f"got {tuple(x.shape)}. Use Flatten1d in front of the layer."
            )
        has_batches = x.dim() == 2
        input_shape = x.shape if has_batches else (1, -1)
        output_shape = (x.shape[0], -1) if has_batches else (-1,)

        x = x.view(*input_shape)
        if self.training:
            y = self._mathops.quantize(self._batch_norm(self._linear(x)))
        else:
            y = self._forward_as_hardware(x)
        return y.view(*output_shape)

    def _forward_as_hardware(self, x: torch.Tensor) -> torch.Tensor:
        weights, bias = self._get_folded_params()
        device = torch.device("cpu") if x.device.type == "mps" else x.device
        y = torch.matmul(x.to(device).double(), weights.to(device).double().t())
        y = y + bias.to(device).double()
        return self._mathops.quantize(y).to(device=x.device, dtype=x.dtype)

    def _get_folded_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        bn_mean = cast(torch.Tensor, self._batch_norm.running_mean)
        bn_variance = cast(torch.Tensor, self._batch_norm.running_var)
        bn_epsilon = self._batch_norm.eps

        lin_weight = self._linear.weight
        lin_bias = (
            torch.zeros_like(bn_mean)
            if self._linear.bias is None
            else self._linear.bias
        )

        std = torch.sqrt(bn_variance + bn_epsilon)
        weights = lin_weight / std[:, None]
        bias = (lin_bias - bn_mean) / std
        if self._batch_norm.affine:
            weights = (self._batch_norm.weight * weights.t()).t()
            bias = self._batch_norm.weight * bias + self._batch_norm.bias
        return self._mathops.quantize(weights), self._mathops.quantize(bias)

    def get_params(self) -> tuple[list[list[float]], list[float]]:
        weights, bias = self._get_folded_params()
        return weights.tolist(), bias.tolist()

    def get_params_quant(self) -> tuple[list[list[int]], list[int]]:
        weights, bias = self.get_params()
        q_weights = [[self._config.cut_as_integer(w) for w in row] for row in weights]
        q_bias = list(map(self._config.cut_as_integer, bias))  # type: ignore
        return q_weights, q_bias

    def create_design(self, name: str) -> LinearDesign:
        weights, bias = self.get_params_quant()
        return LinearDesign(
            in_feature_num=self._linear.in_features,
            out_feature_num=self._linear.out_features,
            total_bits=self._mathops.config.total_bits,
            frac_bits=self._mathops.config.frac_bits,
            weights=weights,
            bias=bias,
            name=name,
        )
