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


def _verilog_values(array: str) -> list[str]:
    """Values of a Verilog concatenation, the value at the LSB first."""
    content = array.strip().removeprefix("{").removesuffix("}")
    return [value.strip() for value in reversed(content.split(",")) if value.strip()]


def parameter_rom_content(
    weights: str,
    bias: str,
    bitwidth: int,
    size_input: int,
    size_output: int,
    num_mult: int,
) -> str:
    """LUTROM_DATA of LINEAR_ARRAY from WEIGHTS and BIAS as Verilog concatenations.

    The values are sorted as in build_parameter_memory: per neuron its weights,
    its bias and num_mult - 1 zeros. Missing values at the MSB side are 0, as
    for a too short constant in Verilog.
    """
    zero = f"{bitwidth}'d0"

    def padded(values: list[str], size: int) -> list[str]:
        return (values + [zero] * size)[:size]

    weight_values = padded(_verilog_values(weights), size_input * size_output)
    bias_values = padded(_verilog_values(bias), size_output)
    memory: list[str] = []
    for neuron in range(size_output):
        memory += weight_values[neuron * size_input : (neuron + 1) * size_input]
        memory += [bias_values[neuron]] + [zero] * (num_mult - 1)
    return "{ " + ", ".join(reversed(memory)) + " }"


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    path2shared: str | Path | None = None,
) -> None:
    """Writes a linear module and the modules it instantiates.

    For linear_array weights and bias go into the LUTROM_DUAL module
    lutrom_dual_port_<id>_params, which is written to path2save. The layout is
    the one of build_parameter_memory. Port A reads NUM_MULT weights per cycle,
    port B the bias of the current neuron.

    :param path2shared: Folder for the instantiated modules, which are the same
        for all linear layers (default: path2save)
    """
    shared_dir = path2save if path2shared is None else path2shared

    if type == "linear_array":
        rom_id = f"{id}_params"
        _load_and_plugin(
            type="lutrom_dual_port",
            id=rom_id,
            params={
                "BITWIDTH": params["BITWIDTH"],
                "ROMWIDTH": (params["SIZE_INPUT"] + params["NUM_MULT"])
                * params["SIZE_OUTPUT"],
                "NUM_PARALLEL_A": params["NUM_MULT"],
                "ALIGNED_A": 1,
                "NUM_PARALLEL_B": 1,
                "ALIGNED_B": 0,
                "LUTROM_DATA": parameter_rom_content(
                    weights=params["WEIGHTS"],
                    bias=params["BIAS"],
                    bitwidth=params["BITWIDTH"],
                    size_input=params["SIZE_INPUT"],
                    size_output=params["SIZE_OUTPUT"],
                    num_mult=params["NUM_MULT"],
                ),
            },
            packages=["bram"],
            path2save=path2save,
        )
        params = {k: v for k, v in params.items() if k not in ("WEIGHTS", "BIAS")} | {
            "ROM_MODULE": f"lutrom_dual_port_{rom_id}".upper()
        }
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
