from pathlib import Path
from typing import Any

import elasticai.creator.ir2verilog as ir
from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator.ir import Registry, attribute
from elasticai.creator.ir2verilog import Ir2Verilog, factory
from elasticai.creator_plugins.mac.utils import mac_core_parameters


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

    :param weights: One row per neuron, in the order of the software layer
    :param bias: One value per neuron, in the order of the software layer
    :param bitwidth: Bitwidth of a single value
    :param num_mult: Number of multipliers, a word holds num_mult consecutive weights and
        the weight of multiplier k sits at bits [k * bitwidth +: bitwidth]
    :return: The weight words of all neurons, one zero word and one word per bias.
        As for WEIGHTS and BIAS of LINEAR_ARRAY, the last value comes first in hardware.
    """
    minimum, maximum = -(1 << (bitwidth - 1)), (1 << (bitwidth - 1)) - 1

    def to_word(value: int) -> int:
        if not minimum <= value <= maximum:
            raise ValueError(f"Value {value} does not fit into {bitwidth} bits")
        return value & ((1 << bitwidth) - 1)

    if len(weights) != len(bias):
        raise ValueError("weights and bias need one entry per neuron")
    flat = [to_word(value) for row in reversed(weights) for value in reversed(row)]
    if len(flat) % num_mult != 0:
        raise ValueError("The number of inputs has to be divisible by num_mult")
    words = [
        sum(flat[i + k] << (k * bitwidth) for k in range(num_mult))
        for i in range(0, len(flat), num_mult)
    ]
    return words + [0] + [to_word(value) for value in reversed(bias)]


def _verilog_values(array: str) -> list[str]:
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
    use_lut_mult: bool = False,
) -> None:
    """Writes a linear module and the modules it instantiates.

    For linear_array the weights (all neurons one after the other, read word-wise
    with NUM_MULT values) and the bias (one value per neuron) go into two
    LUTROM_SINGLE modules, lutrom_single_port_<id>_weights and lutrom_single_port_<id>_bias,
    which are written to path2save. The layer uses the MAC_CORE directly, so no MAC
    module is written.

    :param type: linear_array, linear_array_pipelined, linear_bram or
        linear_bram_pipelined
    :param id: Identifier, the files and modules carry it as suffix
    :param params: Parameters of the module
    :param packages: Plugin packages which provide the type, e.g. ["linear"]
    :param path2save: Folder of the generated files
    :param path2shared: Folder for the instantiated modules, which are the same
        for all linear layers (default: path2save)
    :param use_lut_mult: False: the multipliers use the DSP slices (mult_dsp_signed), True:
        only logic cells (mult_lut_signed, ADDER_FULL and ADDER_HALF are written with it)
    """
    multiplier = "mult_lut_signed" if use_lut_mult else "mult_dsp_signed"
    shared_dir = path2save if path2shared is None else path2shared

    if type == "linear_array":
        weights_id, bias_id = f"{id}_weights", f"{id}_bias"
        _load_and_plugin(
            type="lutrom_single_port",
            id=weights_id,
            params={
                "BITWIDTH": params["BITWIDTH"],
                "ROMWIDTH": params["SIZE_INPUT"] * params["SIZE_OUTPUT"],
                "NUM_PARALLEL": params["NUM_MULT"],
                "ALIGNED": 1,
                "LUTROM_DATA": params["WEIGHTS"],
            },
            packages=["bram"],
            path2save=path2save,
        )
        _load_and_plugin(
            type="lutrom_single_port",
            id=bias_id,
            params={
                "BITWIDTH": params["BITWIDTH"],
                "ROMWIDTH": params["SIZE_OUTPUT"],
                "NUM_PARALLEL": 1,
                "ALIGNED": 0,
                "LUTROM_DATA": params["BIAS"],
            },
            packages=["bram"],
            path2save=path2save,
        )
        params = {k: v for k, v in params.items() if k not in ("WEIGHTS", "BIAS")} | {
            "ROM_MODULE_WEIGHTS": f"lutrom_single_port_{weights_id}".upper(),
            "ROM_MODULE_BIAS": f"lutrom_single_port_{bias_id}".upper(),
        }
    _load_and_plugin(
        type=type, id=id, params=params, packages=packages, path2save=path2save
    )
    if type in ("linear_array", "linear_array_pipelined"):
        _load_and_plugin(
            type=multiplier,
            id="",
            params={"BITWIDTH": params["BITWIDTH"]},
            packages=["multipliers"] + (["adders"] if "lut" in multiplier else []),
            path2save=shared_dir,
        )
        _load_and_plugin(
            type="mac_core",
            id="",
            params=mac_core_parameters(params),
            packages=["mac"],
            path2save=shared_dir,
        )
        return
    if type in ("linear_bram", "linear_bram_pipelined"):
        num_words = (
            params["SIZE_OUTPUT"] * params["SIZE_INPUT"] // params["NUM_MULT"]
            + 1
            + params["SIZE_OUTPUT"]
        )
        _load_and_plugin(
            type="bram_dual_port",
            id="",
            params={
                "BITWIDTH": params["BITWIDTH"] * params["NUM_MULT"],
                "RAMWIDTH": num_words,
                "DATAFILE": '""',
            },
            packages=["bram"],
            path2save=shared_dir,
            module_name="bram_dual",
        )
    _load_and_plugin(
        type=multiplier,
        id="",
        params={"BITWIDTH": params["BITWIDTH"]},
        packages=["multipliers"] + (["adders"] if "lut" in multiplier else []),
        path2save=shared_dir,
    )
    _load_and_plugin(
        type="mac_core",
        id="",
        params=mac_core_parameters(params),
        packages=["mac"],
        path2save=shared_dir,
    )
