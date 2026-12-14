from enum import Enum
from typing import Any, Protocol

import torch
import torch.nn as nn

from elasticai.creator.nn.integer._dtypes import FLOAT_DTYPES, INT_DTYPES, check_dtype
from elasticai.creator.nn.integer.math_operations.math_operations import MathOperations
from elasticai.creator.nn.integer.quant_utils.calculate_quant_params import (
    calculate_asymmetric_quant_params,
    calculate_symmetric_quant_params,
)
from elasticai.creator.nn.integer.quant_utils.Observers import BaseObserver


def _quantize_tensor(
    x: torch.Tensor,
    scale_factor: torch.Tensor,
    zero_point: torch.Tensor | int,
    lower: int,
    upper: int,
) -> torch.Tensor:
    return (
        (x / scale_factor + zero_point)
        .round()
        .to(torch.float32)
        .clamp(min=lower, max=upper)
        .to(torch.int32)
    )


class QuantScheme(Enum):
    """Quantization scheme: symmetric or asymmetric, signed or unsigned.

    For 8 bits the integer ranges are `[-128, 127]` (asymmetric signed),
    `[-127, 127]` (symmetric signed) and `[0, 255]` (asymmetric unsigned).

    `SYMMETRIC_UNSIGNED` is not supported: `QParams` raises a `ValueError` if
    it is passed as scheme.
    """

    ASYMMETRIC_SIGNED = "asymmetric_signed"
    SYMMETRIC_SIGNED = "symmetric_signed"
    ASYMMETRIC_UNSIGNED = "asymmetric_unsigned"
    SYMMETRIC_UNSIGNED = "symmetric_unsigned"

    @property
    def is_symmetric(self) -> bool:
        """Whether the scheme has a fixed zero point of 0."""
        return self in (QuantScheme.SYMMETRIC_SIGNED, QuantScheme.SYMMETRIC_UNSIGNED)

    @property
    def is_signed(self) -> bool:
        """Whether the scheme uses a signed integer range."""
        return self in (QuantScheme.ASYMMETRIC_SIGNED, QuantScheme.SYMMETRIC_SIGNED)


class QParams(nn.Module):
    """Quantization parameters for one tensor: scale factor, zero point, range.

    The float range is tracked by `observer`. The integer range follows from
    `quant_bits` and `scheme` (see `QuantScheme`).

    `quant_bits` is a plain `int` and is saved in the state dict as extra
    state. State dicts that store it as a `quant_bits` tensor, as the former
    `MPQParams.QParams` did, can still be loaded.

    Args:
        quant_bits: Bit width of the quantized values.
        observer: Observer that tracks the float range in its `min_float` and
            `max_float` buffers.
        scheme: The quantization scheme.

    Raises:
        ValueError: If `scheme` is `QuantScheme.SYMMETRIC_UNSIGNED`, which is not
            supported.
    """

    min_float: torch.Tensor
    max_float: torch.Tensor
    min_quant: torch.Tensor
    max_quant: torch.Tensor
    scale_factor: torch.Tensor
    zero_point: torch.Tensor
    eps: torch.Tensor

    observer: BaseObserver
    quant_bits: int
    scheme: QuantScheme
    math_ops: MathOperations

    def __init__(
        self,
        quant_bits: int,
        observer: BaseObserver,
        scheme: QuantScheme,
    ):
        super().__init__()

        if scheme is QuantScheme.SYMMETRIC_UNSIGNED:
            raise ValueError(
                f"quantization scheme {scheme} is not supported, use "
                f"{QuantScheme.ASYMMETRIC_UNSIGNED} or one of the signed schemes"
            )

        self.observer = observer
        self.quant_bits = quant_bits
        self.scheme = scheme

        self.register_buffer(
            "min_float", torch.ones((1), dtype=torch.float32, requires_grad=False)
        )
        self.register_buffer(
            "max_float", torch.ones((1), dtype=torch.float32, requires_grad=False)
        )
        self.register_buffer(
            "min_quant", torch.zeros((1), dtype=torch.int32, requires_grad=False)
        )
        self.register_buffer(
            "max_quant", torch.zeros((1), dtype=torch.int32, requires_grad=False)
        )
        self.register_buffer(
            "scale_factor", torch.ones((1), dtype=torch.float32, requires_grad=False)
        )
        self.register_buffer(
            "zero_point", torch.zeros((1), dtype=torch.int32, requires_grad=False)
        )
        self.register_buffer(
            "eps",
            torch.tensor(
                (torch.finfo(torch.float32).eps),
                dtype=torch.float32,
                requires_grad=False,
            ),
        )

        self._calculate_quant_range()
        self.math_ops = MathOperations()

    @property
    def is_symmetric(self) -> bool:
        """Whether the zero point is fixed to 0."""
        return self.scheme.is_symmetric

    @property
    def is_signed(self) -> bool:
        """Whether the integer range is signed."""
        return self.scheme.is_signed

    def _calculate_quant_range(self):
        if self.is_signed:
            min_value = -(2 ** (self.quant_bits - 1)) + (
                1 if self.is_symmetric else 0
            )  # -127 or -128 for 8 bits
            self.min_quant.copy_(torch.tensor(min_value))

            self.max_quant.copy_(
                torch.tensor((2 ** (self.quant_bits - 1)) - 1)  # 127 for 8 bits
            )
        else:
            self.min_quant.copy_(torch.tensor(0))  # 0 for 8 bits
            self.max_quant.copy_(
                torch.tensor((2**self.quant_bits) - 1)
            )  # 255 for 8 bits

    def update_quant_params(self, x: torch.Tensor) -> None:
        """Observe `x` and recalculate scale factor, zero point and float range.

        Args:
            x: Float tensor to observe.

        Raises:
            TypeError: If `x` is not a `torch.Tensor` or does not have a
                floating-point dtype.
        """
        check_dtype("x", x, *FLOAT_DTYPES)
        self.observer(x)
        calculate_quant_params_fn = (
            calculate_symmetric_quant_params
            if self.is_symmetric
            else calculate_asymmetric_quant_params
        )
        scale_factor, zero_point, min_float, max_float = calculate_quant_params_fn(
            min_quant=self.min_quant,
            max_quant=self.max_quant,
            min_float=self.observer.min_float,
            max_float=self.observer.max_float,
            eps=self.eps,
        )

        for attr, value in zip(
            [self.scale_factor, self.zero_point, self.min_float, self.max_float],
            [scale_factor, zero_point, min_float, max_float],
        ):
            attr.copy_(value)

    def set_scale_factor(self, given_scale_factor: torch.Tensor) -> None:
        """Overwrite the scale factor.

        Args:
            given_scale_factor: The new scale factor.

        Raises:
            TypeError: If `given_scale_factor` is not a `torch.Tensor` or does not
                have a floating-point dtype.
        """
        check_dtype("given_scale_factor", given_scale_factor, *FLOAT_DTYPES)
        self.scale_factor.copy_(given_scale_factor)

    def set_zero_point(self, given_zero_point: torch.Tensor) -> None:
        """Overwrite the zero point.

        Args:
            given_zero_point: The new zero point.

        Raises:
            TypeError: If `given_zero_point` is not a `torch.Tensor` or does not
                have an integer dtype.
        """
        check_dtype("given_zero_point", given_zero_point, *INT_DTYPES)
        self.zero_point.copy_(given_zero_point)

    def set_quant_range(self, given_quant_bits: int) -> None:
        """Change the bit width and recalculate the integer range.

        Args:
            given_quant_bits: The new bit width.
        """
        self.quant_bits = given_quant_bits
        self._calculate_quant_range()

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize a float tensor.

        Computes `round(x / scale_factor + zero_point)`, clamped to the integer
        range.

        Args:
            x: Float tensor to quantize.

        Returns:
            The quantized tensor with dtype `torch.int32`, on the device of `x`.

        Raises:
            TypeError: If `x` is not a `torch.Tensor` or does not have a
                floating-point dtype.
        """
        check_dtype("x", x, *FLOAT_DTYPES)
        scale_factor = self.scale_factor.to(x.device)
        zero_point = self.zero_point.to(x.device)

        return _quantize_tensor(
            x, scale_factor, zero_point, self.min_quant.item(), self.max_quant.item()
        )

    def dequantize(self, x_q: torch.Tensor) -> torch.Tensor:
        """Map a quantized tensor back to float values.

        Computes `(x_q - zero_point) * scale_factor`.

        Args:
            x_q: Quantized tensor with dtype `torch.int32`.

        Returns:
            The dequantized tensor with dtype `torch.float32`.

        Raises:
            TypeError: If `x_q` is not a `torch.Tensor` or does not have dtype
                `torch.int32`.
        """
        zero_point = self.zero_point.to(x_q.device)
        scale_factor = self.scale_factor.to(x_q.device)
        return ((x_q.to(torch.float32) - zero_point) * scale_factor).to(torch.float32)

    def get_extra_state(self) -> dict[str, Any]:
        return {"quant_bits": self.quant_bits}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        self.set_quant_range(int(state["quant_bits"]))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key_names = [
            "min_float",
            "max_float",
            "min_quant",
            "max_quant",
            "scale_factor",
            "zero_point",
        ]
        for key in key_names:
            value = getattr(self, key)
            value.data = state_dict[prefix + key].data
            state_dict.pop(prefix + key)

        # `quant_bits` is extra state now; older MPQ state dicts store a tensor.
        # Restore it without recalculating the range loaded above.
        if prefix + "_extra_state" in state_dict:
            self.quant_bits = int(state_dict.pop(prefix + "_extra_state")["quant_bits"])
        elif prefix + "quant_bits" in state_dict:
            self.quant_bits = int(state_dict.pop(prefix + "quant_bits").item())

    def __str__(self):
        return ", ".join(
            [
                f"min_float: {self.min_float.item():.6f}",
                f"max_float: {self.max_float.item():.6f}",
                f"min_quant: {int(self.min_quant.item())}",
                f"max_quant: {int(self.max_quant.item())}",
                f"quant_bits: {self.quant_bits}",
                f"scale_factor: {self.scale_factor.item():.10f}",
                f"zero_point: {int(self.zero_point.item())}",
            ]
        )


class AsymmetricSignedQParams(QParams):
    """Signed quantization parameters with a variable zero point."""

    def __init__(self, quant_bits: int, observer: BaseObserver):
        super().__init__(quant_bits, observer, QuantScheme.ASYMMETRIC_SIGNED)


class SymmetricSignedQParams(QParams):
    """Signed quantization parameters with zero point 0."""

    def __init__(self, quant_bits: int, observer: BaseObserver):
        super().__init__(quant_bits, observer, QuantScheme.SYMMETRIC_SIGNED)


class AsymmetricUnsignedQParams(QParams):
    """Unsigned quantization parameters with a variable zero point."""

    def __init__(self, quant_bits: int, observer: BaseObserver):
        super().__init__(quant_bits, observer, QuantScheme.ASYMMETRIC_UNSIGNED)


class QParamsFactory(Protocol):
    """Callable that creates a `QParams` object, such as a `QParams` subclass.

    Layers take a factory instead of a `QParams` object so that every layer
    gets its own instance with its own observer.
    """

    def __call__(self, quant_bits: int, observer: BaseObserver) -> QParams: ...
