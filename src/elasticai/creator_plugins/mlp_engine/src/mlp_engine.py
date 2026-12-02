import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from elasticai.creator.file_generation.resource_utils import read_text
from elasticai.creator.hdl_ir import DataGraph
from elasticai.creator.ir2verilog import (
    Code,
    Registry,
    TemplateDirector,
    type_handler_iterable,
)

_PARAMETERS = (
    "BITWIDTH",
    "FRAC_WIDTH",
    "ACC_WIDTH",
    "NUM_MULT",
    "NUM_LAYERS",
    "SIZE_INPUT",
    "SIZE_OUTPUT",
    "MAX_DIM",
    "MAX_HIDDEN",
)


def _wrap(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def num_params(dimensions: Sequence[int]) -> int:
    """Number of bias and weight values of all layers."""
    return sum(o + o * i for i, o in zip(dimensions[:-1], dimensions[1:]))


def layer_offsets(dimensions: Sequence[int]) -> list[int]:
    """Start of the parameters of each layer in the parameter memory."""
    offsets, start = [], 0
    for in_features, out_features in zip(dimensions[:-1], dimensions[1:]):
        offsets.append(start)
        start += out_features + out_features * in_features
    return offsets


def computation_cycles(dimensions: Sequence[int], num_mult: int) -> int:
    """Number of clock cycles of one run."""
    return 1 + sum(
        o * (-(-i // num_mult) + 2) for i, o in zip(dimensions[:-1], dimensions[1:])
    )


def steps_from_table(
    table: Sequence[int], total_bits: int
) -> tuple[list[int], list[int]]:
    """Step function of a table with one output per input -2^(total_bits-1), ...

    Returns the thresholds and the values: the value of the first threshold
    which is not below the input, else the last value.
    """
    thresholds, values = [], []
    for index, value in enumerate(table[:-1]):
        if value != table[index + 1]:
            thresholds.append(index - 2 ** (total_bits - 1))
            values.append(value)
    values.append(table[-1])
    return thresholds, values


def tanh_steps(total_bits: int, frac_bits: int) -> tuple[list[int], list[int]]:
    """Tanh of the VHDL design: trunc(tanh(x * 2^-frac_bits) * 2^frac_bits)"""
    steps = 2**frac_bits
    table = [
        int(math.tanh(x / steps) * steps)
        for x in range(-(2 ** (total_bits - 1)), 2 ** (total_bits - 1))
    ]
    return steps_from_table(table, total_bits)


def hardware_forward(params: Mapping[str, Any], data: Sequence[int]) -> list[int]:
    """Integer result of the hardware for one input vector."""
    bits, frac, acc_bits = params["BITWIDTH"], params["FRAC_WIDTH"], params["ACC_WIDTH"]
    dimensions, memory = params["LAYER_DIMS"], params["PARAMS"]
    thresholds, values = params["ACT"]
    maximum, minimum = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))

    def cut(acc: int) -> int:
        value = _wrap(acc >> frac, bits)
        if value < 0 and acc & ((1 << frac) - 1):
            value = _wrap(value + 1, bits)
        if acc > 0 and value < 0:
            return maximum
        if acc < 0 and value > 0:
            return minimum
        return value

    def activation(value: int) -> int:
        for threshold, result in zip(thresholds, values):
            if value <= threshold:
                return result
        return values[-1]

    x = list(data)
    for layer, offset in enumerate(layer_offsets(dimensions)):
        in_features, out_features = dimensions[layer], dimensions[layer + 1]
        weights = memory[offset + out_features :]
        y = []
        for neuron in range(out_features):
            acc = _wrap(memory[offset + neuron] << frac, acc_bits)
            for i in range(in_features):
                acc = _wrap(acc + x[i] * weights[neuron * in_features + i], acc_bits)
            value = cut(acc)
            y.append(activation(value) if params["LAYER_ACT"][layer] else value)
        x = y
    return x


def check_parameters(params: Mapping[str, Any]) -> None:
    """Rejects configurations which the hardware cannot compute correctly."""
    bits, frac, acc_bits = params["BITWIDTH"], params["FRAC_WIDTH"], params["ACC_WIDTH"]
    if not 2 <= bits <= 16:
        raise ValueError("BITWIDTH has to be between 2 and 16")
    if not 0 <= frac < bits:
        raise ValueError("FRAC_WIDTH has to be between 0 and BITWIDTH - 1")
    if not bits + frac <= acc_bits <= 32:
        raise ValueError("ACC_WIDTH has to be between BITWIDTH + FRAC_WIDTH and 32")
    if params["NUM_MULT"] < 1:
        raise ValueError("NUM_MULT has to be at least 1")
    dimensions = params["LAYER_DIMS"]
    if len(dimensions) < 2 or any(d < 1 for d in dimensions):
        raise ValueError("LAYER_DIMS needs at least two values of at least 1")
    if len(params["LAYER_ACT"]) != len(dimensions) - 1:
        raise ValueError("LAYER_ACT needs one value per layer")
    memory = params["PARAMS"]
    if len(memory) != num_params(dimensions):
        raise ValueError(
            f"PARAMS needs {num_params(dimensions)} values for LAYER_DIMS {dimensions}"
        )
    if any(not -(2 ** (bits - 1)) <= v < 2 ** (bits - 1) for v in memory):
        raise ValueError("The values of PARAMS have to fit into BITWIDTH")


def _concat(values: Sequence[int], bits: int) -> str:
    return "{ " + ", ".join(f"{bits}'d{v % 2**bits}" for v in reversed(values)) + " }"


def derived_parameters(params: Mapping[str, Any]) -> dict[str, Any]:
    """Verilog parameters which follow from LAYER_DIMS."""
    dimensions = list(params["LAYER_DIMS"])
    return {
        "NUM_LAYERS": len(dimensions) - 1,
        "SIZE_INPUT": dimensions[0],
        "SIZE_OUTPUT": dimensions[-1],
        "MAX_DIM": max(dimensions),
        "MAX_HIDDEN": max(dimensions[1:-1], default=1),
    }


def _check_bram(params: Mapping[str, Any]) -> None:
    """Each port of the dual port BRAM feeds one multiplier."""
    if params["NUM_MULT"] > 2:
        raise ValueError(
            f"mlp_engine_bram supports NUM_MULT 1 or 2, got {params['NUM_MULT']}"
        )


def _generate(
    impl: DataGraph, file: str, replaced: Mapping[str, str], use_bram: bool
) -> Iterable[Code]:
    attributes = dict(impl.attributes)
    check_parameters(attributes)
    if use_bram:
        _check_bram(attributes)
    dimensions = list(attributes["LAYER_DIMS"])
    bits_dim = (max(dimensions) + attributes["NUM_MULT"]).bit_length()
    bits_adr = max(1, (num_params(dimensions) - 1).bit_length())
    director = TemplateDirector()
    for name in _PARAMETERS + (("NUM_PARAMS", "BRAM_PATH") if use_bram else ()):
        director.parameter(name)
    localparams = ("LAYER_DIMS", "LAYER_OFFSETS", "LAYER_ACT")
    for name in localparams if use_bram else ("NUM_PARAMS",) + localparams:
        director.localparam(name)
    for module, new_name in replaced.items():
        director.replace_instance_name(module, new_name)
    template = (
        director.add_module_name()
        .set_prototype(
            "\n".join(read_text("elasticai.creator_plugins.mlp_engine", file))
        )
        .build()
    )
    values = derived_parameters(attributes) | {
        "NUM_PARAMS": num_params(dimensions),
        "LAYER_DIMS": _concat(dimensions, bits_dim),
        "LAYER_OFFSETS": _concat(layer_offsets(dimensions), bits_adr),
        "LAYER_ACT": _concat([int(a) for a in attributes["LAYER_ACT"]], 1),
    }
    if use_bram:
        values["BRAM_PATH"] = f'"{attributes.get("BRAM_PATH", "")}"'
    return [
        (
            impl.name,
            template.substitute(
                module_name=attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **(attributes | values),
            ),
        )
    ]


@type_handler_iterable()
def mlp_engine_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    """Bias and weights in the LUTROM module ROM_MODULE, any NUM_MULT."""
    return _generate(
        impl,
        "verilog/mlp_engine_array.v",
        {
            "ACT_PRECOMPUTED_SCALAR": impl.attributes["ACT_MODULE"],
            "LUTROM": impl.attributes["ROM_MODULE"],
        },
        use_bram=False,
    )


@type_handler_iterable()
def mlp_engine_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    """Bias and weights in BRAM_DUAL, preloaded from BRAM_PATH, NUM_MULT 1 or 2."""
    return _generate(
        impl,
        "verilog/mlp_engine_bram.v",
        {"ACT_PRECOMPUTED_SCALAR": impl.attributes["ACT_MODULE"]},
        use_bram=True,
    )
