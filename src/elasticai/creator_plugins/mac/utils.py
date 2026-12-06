from pathlib import Path
from typing import Any

import elasticai.creator.ir2verilog as ir
from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator.ir import Registry, attribute
from elasticai.creator.ir2verilog import Ir2Verilog, factory


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
) -> None:
    design = _build_verilog_implementation(type=type, id=id, params=params)

    build_dir = Path(path2save)
    build_dir.mkdir(parents=True, exist_ok=True)

    translate = _prepare_translator(packages)
    for name, content in translate(design, Registry()):
        (build_dir / name).write_text("".join(content))


def mac_core_parameters(params: dict[str, Any]) -> dict[str, Any]:
    """Parameters of the type mac_core (or mac_core_seq) for the parameters of a layer.

    :param params: Parameters of the layer with BITWIDTH, NUM_MULT, BITS_SCALE_BIAS,
        BITS_SCALE_DOUT and optionally BITS_OVERSIZE (default: 1)
    :return: The five parameters of the MAC core
    """
    return {
        "BITWIDTH": params["BITWIDTH"],
        "NUM_MULT": params["NUM_MULT"],
        "BITS_OVERSIZE": params.get("BITS_OVERSIZE", 1),
        "BITS_SCALE_BIAS": params["BITS_SCALE_BIAS"],
        "BITS_SCALE_DOUT": params["BITS_SCALE_DOUT"],
    }


def estimate_bits_oversize(
    weights: list[list[int]],
    bias: list[int],
    bitwidth: int,
    bits_scale_bias: int,
    bits_scale_dout: int,
) -> int:
    """BITS_OVERSIZE of MAC_CORE for fixed weights, safe for every signed input.

    weights has one row per neuron. Only the final sum has to fit into the
    accumulator, as intermediate sums may wrap around in two's complement.
    """
    input_min = -(1 << (bitwidth - 1))
    input_max = (1 << (bitwidth - 1)) - 1
    round_half = (1 << bits_scale_dout) >> 1
    width = 0
    for row, offset in zip(weights, bias, strict=True):
        start = (offset << bits_scale_bias) + round_half
        high = start + sum(max(w * input_min, w * input_max) for w in row)
        low = start + sum(min(w * input_min, w * input_max) for w in row)
        width = max(width, _signed_width(high), _signed_width(low))
    return max(
        width - 2 * bitwidth,
        # lower limits to keep the bit slices in mac_core.v valid
        bits_scale_bias - bitwidth + 1,
        bits_scale_dout - bitwidth + 1,
        0,
    )


def _signed_width(value: int) -> int:
    return (value if value >= 0 else ~value).bit_length() + 1


def _build_verilog_implementation(
    type: str, id: str, params: dict[str, Any]
) -> ir.DataGraph:
    mod_name = f"{type}_{id}" if id else f"{type}"
    return factory.graph(
        attributes=attribute(**params),
        type=type,
        name=mod_name.lower(),
    )


def _prepare_translator(plugin_types: list[str]) -> Ir2Verilog:
    _translate = Ir2Verilog()
    loader = ir.PluginLoader(_translate)
    for plugin in plugin_types:
        loader.load_from_package(plugin)
    return _translate
