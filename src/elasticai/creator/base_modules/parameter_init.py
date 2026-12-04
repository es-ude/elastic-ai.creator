import warnings
from typing import Protocol, cast

import torch

from elasticai.creator.base_modules.math_operations import InitParameter, Quantize

_WEIGHTED_LAYERS = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)


class _Operations(Quantize, InitParameter, Protocol): ...


def quantized_layers(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """Linear and convolution layers with an operations object which provides
    quantize and init_parameter, in the order of model.named_modules(). For a
    Sequential this is the order of the forward pass.
    """
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, _WEIGHTED_LAYERS)
        and callable(getattr(getattr(module, "_operations", None), "quantize", None))
        and callable(
            getattr(getattr(module, "_operations", None), "init_parameter", None)
        )
    ]


def _operations(layer: torch.nn.Module) -> _Operations:
    return cast(_Operations, getattr(layer, "_operations"))


def _weight(layer: torch.nn.Module) -> torch.Tensor:
    weight = layer.weight
    assert isinstance(weight, torch.Tensor)
    return weight


def _bias(layer: torch.nn.Module) -> torch.Tensor | None:
    bias = layer.bias
    assert bias is None or isinstance(bias, torch.Tensor)
    return bias


def nonzero_fraction(layer: torch.nn.Module, param: torch.Tensor) -> float:
    """Share of the values which the quantization of the layer does not round
    to zero.
    """
    with torch.no_grad():
        return float((_operations(layer).quantize(param) != 0).float().mean())


def zero_weight_layers(model: torch.nn.Module) -> list[str]:
    """Names of the layers whose quantized weights are all zero.

    Such a layer outputs only its bias, independent of the input.
    """
    return [
        name
        for name, layer in quantized_layers(model)
        if nonzero_fraction(layer, _weight(layer)) == 0.0
    ]


def warn_if_zero_weights(layer: torch.nn.Module, name: str | None = None) -> bool:
    """Warn if all quantized weights of the layer are zero.

    The layers of base_modules call it at the end of their constructor.
    Returns True if the warning was raised.
    """
    if nonzero_fraction(layer, _weight(layer)) != 0.0:
        return False
    kind = type(layer).__name__
    label = kind if name is None else f"'{name}' ({kind})"
    warnings.warn(
        f"All quantized weights of layer {label} are zero, "
        "the layer does not depend on its input and the training may not work",
        UserWarning,
        stacklevel=3,
    )
    return True


def warn_zero_weights(model: torch.nn.Module) -> list[str]:
    """Warn for each layer of the model whose quantized weights are all zero.

    Returns the names of these layers.
    """
    return [
        name
        for name, layer in quantized_layers(model)
        if warn_if_zero_weights(layer, name)
    ]


def _fan_in(layer: torch.nn.Module) -> int:
    return int(_weight(layer)[0].numel())


def _is_zero(layer: torch.nn.Module, with_bias: bool) -> bool:
    params = [_weight(layer)]
    bias = _bias(layer)
    if with_bias and bias is not None:
        params.append(bias)
    return all(nonzero_fraction(layer, p) == 0.0 for p in params)


def is_blocked(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    """Two consecutive layers block the training.

    The quantized weights and bias of the first layer are all zero, so its
    outputs do not depend on the input. The quantized weights of the second
    layer are all zero, so the first layer gets no gradient.
    """
    return _is_zero(first, with_bias=True) and _is_zero(second, with_bias=False)


def initialize_parameters(
    model: torch.nn.Module,
    min_steps: float = 1.0,
    max_tries: int = 10,
    generator: torch.Generator | None = None,
) -> list[str]:
    """Initialize again the layers which block the training after quantization.

    For each blocked pair of consecutive layers (see is_blocked) the weights and
    bias of the second layer get new values from U(-bound, bound) with
    bound = max(1 / sqrt(fan_in), min_steps * step of the quantization), see
    init_parameter of the operations. The other layers keep their values.
    Returns the names of the layers which were initialized again.
    Afterwards a warning is raised for each layer with only zero weights
    (see warn_zero_weights).

    :param min_steps:   Bound in steps of the quantization, has to be above 0.5,
                        as quantize rounds smaller values to zero
    :param max_tries:   Number of new draws per layer before a RuntimeError
    """
    if min_steps <= 0.5:
        raise ValueError(f"min_steps has to be above 0.5, got {min_steps}")
    layers = quantized_layers(model)
    changed: list[str] = []
    for (_, first), (name, second) in zip(layers[:-1], layers[1:]):
        tries = 0
        while is_blocked(first, second):
            if tries == max_tries:
                raise RuntimeError(f"layer {name} is still zero after {tries} draws")
            operations = _operations(second)
            fan_in = _fan_in(second)
            operations.init_parameter(_weight(second), fan_in, min_steps, generator)
            bias = _bias(second)
            if bias is not None:
                operations.init_parameter(bias, fan_in, min_steps, generator)
            tries += 1
        if tries > 0:
            changed.append(name)
    warn_zero_weights(model)
    return changed
