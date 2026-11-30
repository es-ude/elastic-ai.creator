from pathlib import Path
from typing import Any

import elasticai.creator.ir2verilog as ir
from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator.ir import Registry, attribute
from elasticai.creator.ir2verilog import Ir2Verilog, factory


def _load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    module_name: str = "",
) -> None:
    def _build_verilog_implementation(
        type: str, id: str, params: dict[str, Any]
    ) -> ir.DataGraph:
        mod_name = f"{type}" + (f"_{id}" if id else "")
        return factory.graph(
            attributes=attribute(**params),
            type=type,
            name=module_name or mod_name.lower(),
        )

    def _prepare_translator(plugin_types: list[str]) -> Ir2Verilog:
        _translate = Ir2Verilog()
        loader = ir.PluginLoader(_translate)
        for plugin in plugin_types:
            loader.load_from_package(plugin)
        return _translate

    design = _build_verilog_implementation(type=type, id=id, params=params)

    build_dir = Path(path2save)
    build_dir.mkdir(parents=True, exist_ok=True)

    translate = _prepare_translator(packages)
    for name, content in translate(design, Registry()):
        (build_dir / name).write_text("".join(content))


def build_parameter_memory(
    weights: list[list[int]], bias: list[int], bitwidth: int, num_mult: int
) -> list[int]:
    """Words of the BRAM of LINEAR_BRAM as unsigned integers in address order.

    weights has one row per neuron, in the order of the software layer. As for
    WEIGHTS and BIAS of LINEAR_ARRAY, the last row and the last value of a row
    come first in hardware. Each neuron ends with its bias, followed by an unused
    word if num_mult is 2.
    """
    minimum, maximum = -(1 << (bitwidth - 1)), (1 << (bitwidth - 1)) - 1

    def to_word(value: int) -> int:
        if not minimum <= value <= maximum:
            raise ValueError(f"Value {value} does not fit into {bitwidth} bits")
        return value & ((1 << bitwidth) - 1)

    if len(weights) != len(bias):
        raise ValueError("weights and bias need one entry per neuron")
    words: list[int] = []
    for row, offset in zip(reversed(weights), reversed(bias)):
        words += [to_word(value) for value in reversed(row)]
        words += [to_word(offset)] + [0] * (num_mult - 1)
    return words


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    path2shared: str | Path | None = None,
) -> None:
    """Writes a linear module and the modules it instantiates.

    :param path2shared: Folder for the instantiated modules, which are the same
        for all linear layers (default: path2save)
    """
    shared_dir = path2save if path2shared is None else path2shared

    _load_and_plugin(
        type=type, id=id, params=params, packages=packages, path2save=path2save
    )
    mac_params = {
        key: params[key]
        for key in (
            "BITWIDTH",
            "NUM_MULT",
            "SIZE_INPUT",
            "BITS_SCALE_BIAS",
            "BITS_SCALE_DOUT",
        )
    }
    if type in ("linear_bram", "linear_bram_pipelined"):
        num_groups_neuron = params["SIZE_INPUT"] // params["NUM_MULT"] + 1
        num_mac_words = params["SIZE_OUTPUT"] * num_groups_neuron
        mac_type = "mac_bram"
        mac_params["INDEX_BITWIDTH"] = (num_mac_words - 1).bit_length()
        _load_and_plugin(
            type="bram_dual_port",
            id="",
            params={
                "BITWIDTH": params["BITWIDTH"],
                "RAMWIDTH": num_mac_words * params["NUM_MULT"],
                "DATAFILE": '""',
            },
            packages=["bram"],
            path2save=shared_dir,
            module_name="bram_dual",
        )
    else:
        mac_type = "mac_array"
    _load_and_plugin(
        type=mac_type,
        id="",
        params=mac_params,
        packages=["mac"],
        path2save=shared_dir,
    )
    _load_and_plugin(
        type="mult_dsp_signed",
        id="",
        params={
            "BITWIDTH": params["BITWIDTH"],
        },
        packages=["multipliers"],
        path2save=shared_dir,
    )
