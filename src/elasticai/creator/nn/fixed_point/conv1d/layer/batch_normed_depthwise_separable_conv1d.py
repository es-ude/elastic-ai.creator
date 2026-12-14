from typing import Any

import torch
from torch.nn.functional import conv1d

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.conv1d import Conv1d as Conv1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.conv1d.design import (
    DepthwiseSeparableConv1dDesign,
)
from elasticai.creator.nn.fixed_point.math_operations import MathOperations

from .batch_normed_conv1d import fold_batch_norm
from .depthwise_separable_conv1d import _create_design, _to_integers


class BatchNormedDepthwiseSeparableConv1d(DesignCreatorModule):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        bias: bool = True,
        device: Any = None,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        bn_affine: bool = True,
    ) -> None:
        """Depthwise separable convolution with a batch normalization behind the pointwise convolution

        In evaluation mode the normalization is folded into the weights and the bias of the
        pointwise convolution, so the hardware is the one of DepthwiseSeparableConv1d.
        """
        super().__init__()
        self._config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
        )
        self._mathops = MathOperations(config=self._config)
        self._signal_length: int | None = None
        self.depthwise = Conv1dBase(
            mathops=self._mathops,
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_channels,
            bias=bias,
            device=device,
        )
        self.pointwise = Conv1dBase(
            mathops=self._mathops,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias,
            device=device,
        )
        self.batch_norm = torch.nn.BatchNorm1d(
            num_features=out_channels,
            eps=bn_eps,
            momentum=bn_momentum,
            affine=bn_affine,
            track_running_stats=True,
            device=device,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() not in (2, 3):
            raise ValueError(
                f"{type(self).__name__} expects an input of shape (channels, length) or "
                f"(batch, channels, length), got {tuple(x.shape)}."
            )
        self._signal_length = x.shape[-1]
        has_batches = x.dim() == 3
        if not has_batches:
            x = x.view(1, *x.shape)
        if self.training:
            y = self._mathops.quantize(
                self.batch_norm(self.pointwise(self.depthwise(x)))
            )
        else:
            y = self._forward_as_hardware(x)
        if not has_batches:
            y = y.squeeze(dim=0)
        return y

    def _forward_as_hardware(self, x: torch.Tensor) -> torch.Tensor:
        weights, bias = self._folded_pointwise()
        device = torch.device("cpu") if x.device.type == "mps" else x.device
        y = conv1d(
            input=self.depthwise(x).to(device).double(),
            weight=weights.to(device).double(),
            bias=bias.to(device).double(),
        )
        return self._mathops.quantize(y).to(device=x.device, dtype=x.dtype)

    def _folded_pointwise(self) -> tuple[torch.Tensor, torch.Tensor]:
        return fold_batch_norm(
            self.pointwise.weight, self.pointwise.bias, self.batch_norm, self._mathops
        )

    def create_design(self, name: str) -> DepthwiseSeparableConv1dDesign:
        if self._signal_length is None:
            raise RuntimeError(
                "The length of the input signal is unknown, run one forward pass first"
            )
        weights, bias = self._folded_pointwise()
        depthwise_bias = (
            torch.zeros(self.depthwise.out_channels)
            if self.depthwise.bias is None
            else self.depthwise.bias
        )
        return _create_design(
            name,
            self._config,
            self._signal_length,
            self.depthwise,
            self.pointwise,
            _to_integers(
                self._mathops.quantize(self.depthwise.weight[:, 0, :]).tolist(),
                self._config,
            ),
            _to_integers(self._mathops.quantize(depthwise_bias).tolist(), self._config),
            _to_integers(weights[:, :, 0].tolist(), self._config),
            _to_integers(bias.tolist(), self._config),
        )
