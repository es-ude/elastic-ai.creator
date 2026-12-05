from typing import Any

import torch

from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear, Tanh
from elasticai.creator_plugins.mac.utils import estimate_bits_oversize

from .src.mlp_engine import steps_from_table

DIMENSIONS = (32, 20, 14, 3)
TANH_INTERVAL = (-4.0, 3.96875)


class Autoencoder(torch.nn.Module):
    def __init__(
        self,
        dimensions: tuple[int, ...] = DIMENSIONS,
        total_bits: int = 8,
        frac_bits: int = 5,
        num_steps: int = 2**8,
    ) -> None:
        """Fixed-point autoencoder with linear layers and tanh

        Only the encoder runs on the MLP engine. The decoder mirrors it and
        is needed for training.

        :param dimensions:  Number of values from the input to the bottleneck
        :param total_bits:  Total number of bits of all layers
        :param frac_bits:   Number of fraction bits of all layers
        :param num_steps:   Number of steps of the precomputed tanh
        """
        super().__init__()
        self.dimensions = tuple(dimensions)
        self.total_bits = total_bits
        self.frac_bits = frac_bits

        def linear(in_features: int, out_features: int) -> Linear:
            return Linear(
                in_features=in_features,
                out_features=out_features,
                total_bits=total_bits,
                frac_bits=frac_bits,
                bias=True,
            )

        def tanh(interval: tuple[float, float] = TANH_INTERVAL) -> Tanh:
            return Tanh(
                total_bits=total_bits,
                frac_bits=frac_bits,
                num_steps=num_steps,
                sampling_intervall=interval,
            )

        steps = list(zip(dimensions[:-1], dimensions[1:]))
        encoder: list[Linear | Tanh] = []
        for index, (in_features, out_features) in enumerate(steps):
            if index > 0:
                encoder.append(tanh())
            encoder.append(linear(in_features, out_features))
        decoder: list[Linear | Tanh] = []
        for index, (in_features, out_features) in enumerate(reversed(steps)):
            decoder.append(tanh() if index > 0 else tanh((-float("inf"), float("inf"))))
            decoder.append(linear(out_features, in_features))
        self.encoder = Sequential(*encoder)
        self.decoder = Sequential(*decoder)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        return encoded, self.decoder(encoded)


def step_function(
    activation: torch.nn.Module, total_bits: int, frac_bits: int
) -> tuple[list[int], list[int]]:
    """Step function of a fixed-point activation, sampled at every input value."""
    step = 2.0**-frac_bits
    limit = 2 ** (total_bits - 1)
    x = torch.arange(-limit, limit, dtype=torch.float32) * step
    with torch.no_grad():
        y = activation(x)
    table = torch.round(y / step).clamp(-limit, limit - 1).to(torch.int64).tolist()
    return steps_from_table(table, total_bits)


def sequential_parameters(
    sequential: torch.nn.Sequential,
    num_mult: int = 4,
    acc_width: int | None = None,
    activation: tuple[list[int], list[int]] | None = None,
) -> dict[str, Any]:
    """Parameters of the Verilog module for a Sequential

    Each Linear becomes one layer. An activation directly after a Linear is
    applied to the outputs of this layer. The hardware has one activation for
    the whole network: the first activation of the Sequential is used for all
    layers, sampled with step_function.

    :param sequential:  Linear layers of the same fixed-point format, each
                        optionally followed by one activation
    :param num_mult:    Number of multipliers
    :param acc_width:   Bits of the accumulator of MAC_CORE, at least 2 * total_bits.
                        Default: 2 * total_bits plus BITS_OVERSIZE estimated from
                        the weights (as for LINEAR_ARRAY), so no sum overflows
    :param activation:  Step function which replaces the first activation, e.g.
                        tanh_steps for the tanh of the VHDL design
    """
    linears: list[Linear] = []
    layer_act: list[bool] = []
    first_activation: torch.nn.Module | None = None
    for module in sequential:
        if isinstance(module, Linear):
            linears.append(module)
            layer_act.append(False)
        elif not linears:
            raise ValueError("The Sequential has to start with a Linear layer")
        elif layer_act[-1]:
            raise ValueError("Only one activation can follow a Linear layer")
        else:
            layer_act[-1] = True
            first_activation = first_activation or module
    if not linears:
        raise ValueError("The Sequential needs at least one Linear layer")

    total_bits = linears[0]._config.total_bits
    frac_bits = linears[0]._config.frac_bits
    dimensions = [linears[0].in_features]
    memory: list[int] = []
    oversize = 0
    for layer in linears:
        if (layer._config.total_bits, layer._config.frac_bits) != (
            total_bits,
            frac_bits,
        ):
            raise ValueError("All Linear layers need the same fixed-point format")
        if layer.in_features != dimensions[-1]:
            raise ValueError(
                "in_features has to match out_features of the layer before"
            )
        dimensions.append(layer.out_features)
        weights, bias = layer.get_params_quant()
        memory += bias + [value for row in weights for value in row]
        oversize = max(
            oversize,
            estimate_bits_oversize(weights, bias, total_bits, frac_bits, frac_bits),
        )

    if activation is None:
        activation = (
            ([], [0])
            if first_activation is None
            else step_function(first_activation, total_bits, frac_bits)
        )
    return {
        "BITWIDTH": total_bits,
        "FRAC_WIDTH": frac_bits,
        "ACC_WIDTH": 2 * total_bits + oversize if acc_width is None else acc_width,
        "NUM_MULT": num_mult,
        "LAYER_DIMS": dimensions,
        "PARAMS": memory,
        "LAYER_ACT": layer_act,
        "ACT": activation,
    }
