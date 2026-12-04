from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

import torch

from elasticai.creator.base_modules.math_operations import Add, MatMul, Quantize
from elasticai.creator.base_modules.parameter_init import warn_if_zero_weights


class MathOperations(Quantize, Add, MatMul, Protocol): ...


class Linear(torch.nn.Linear):
    def __init__(
        self,
        mathops: MathOperations,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self._mathops = mathops
        self._cached_params: tuple[torch.Tensor, torch.Tensor | None] | None = None
        warn_if_zero_weights(self)

    def _quantize_params(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self._mathops.quantize(self.weight)
        bias = None if self.bias is None else self._mathops.quantize(self.bias)
        return weight, bias

    @contextmanager
    def cached_params(self) -> Iterator[None]:
        self._cached_params = self._quantize_params()
        try:
            yield
        finally:
            self._cached_params = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        params = self._cached_params
        weight, bias = self._quantize_params() if params is None else params
        if bias is None:
            W = self._mathops.matmul(x, weight.T)
        else:
            W = self._mathops.add(a=self._mathops.matmul(x, weight.T), b=bias)
        return self._mathops.quantize(W)
