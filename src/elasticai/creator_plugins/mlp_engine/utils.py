from pathlib import Path
from typing import Any

import elasticai.creator.ir2verilog as ir
from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator.ir import Registry, attribute
from elasticai.creator.ir2verilog import Ir2Verilog, factory
from elasticai.creator_plugins.bram.utils import write_mem_file

MULTIPLIERS = ("mult_dsp_signed", "mult_lut_signed")


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    multiplier: str = "mult_dsp_signed",
    path2shared: str | Path | None = None,
    bram_path: str | None = None,
) -> None:
    """Writes the network together with its activation, memory and multiplier.

    type is mlp_engine_array (parameters in lutrom_single_port_<id>_param) or
    mlp_engine_bram (parameters in BRAM_DUAL, preloaded from the file
    mlp_engine_bram_<id>_params.mem which is written to path2save).

    params holds BITWIDTH, FRAC_WIDTH, ACC_WIDTH, NUM_MULT, LAYER_DIMS, PARAMS,
    LAYER_ACT (one bool per layer) and ACT, the activation function as step
    function (thresholds and values, e.g. from tanh_steps). The same function is
    used after every layer with LAYER_ACT set. sequential_parameters in model.py
    derives all of them from a Sequential.

    :param multiplier:  mult_dsp_signed uses the DSP slices, mult_lut_signed
        only logic cells. The LUT version also writes ADDER_FULL and ADDER_HALF.
    :param path2shared: Folder for the multiplier, the adders and BRAM_DUAL,
        which are the same for all layers (default: path2save)
    :param bram_path: mlp_engine_bram only: path of the memory file as it is
        written into the module, relative to the working directory of the tool
        (default: the file name)
    """
    shared_dir = path2save if path2shared is None else path2shared
    if multiplier not in MULTIPLIERS:
        raise ValueError(f"multiplier has to be one of {MULTIPLIERS}")
    thresholds, values = params["ACT"]
    if not thresholds:
        thresholds, values = [0], [values[0], values[0]]
    act_id = f"{id}_act"
    _load_and_plugin(
        type="precomputed_scalar",
        id=act_id,
        params={
            "BITWIDTH_IN": params["BITWIDTH"],
            "BITWIDTH_OUT": params["BITWIDTH"],
            "NUM_VALUES": len(values),
            "VALUES_X": _concat(thresholds, params["BITWIDTH"]),
            "VALUES_Y": _concat(values, params["BITWIDTH"]),
        },
        packages=["act_func"],
        path2save=path2save,
    )
    engine_params = {k: v for k, v in params.items() if k != "ACT"} | {
        "ACT_MODULE": f"precomputed_scalar_{act_id}".upper()
    }
    if type == "mlp_engine_bram":
        mem_file = f"{type}_{id}_params.mem"
        write_mem_file(
            Path(path2save) / mem_file,
            data=params["PARAMS"],
            bitwidth=params["BITWIDTH"],
        )
        engine_params["BRAM_PATH"] = mem_file if bram_path is None else bram_path
        _load_and_plugin(
            type="bram_dual_port",
            id="",
            params={
                "BITWIDTH": params["BITWIDTH"],
                "RAMWIDTH": len(params["PARAMS"]),
                "DATAFILE": '""',
            },
            packages=["bram"],
            path2save=shared_dir,
            module_name="bram_dual",
        )
    else:
        rom_id = f"{id}_param"
        _load_and_plugin(
            type="lutrom_single_port",
            id=rom_id,
            params={
                "BITWIDTH": params["BITWIDTH"],
                "ROMWIDTH": len(params["PARAMS"]),
                "NUM_PARALLEL": params["NUM_MULT"],
                "LUTROM_DATA": _concat(params["PARAMS"], params["BITWIDTH"]),
            },
            packages=["bram"],
            path2save=path2save,
        )
        engine_params["ROM_MODULE"] = f"lutrom_single_port_{rom_id}".upper()
    _load_and_plugin(
        type=type,
        id=id,
        params=engine_params,
        packages=packages,
        path2save=path2save,
    )
    _load_and_plugin(
        type=multiplier,
        id="",
        params={"BITWIDTH": params["BITWIDTH"]},
        packages=["multipliers"] + (["adders"] if "lut" in multiplier else []),
        path2save=shared_dir,
    )


def _concat(values: list[int], bits: int) -> str:
    return "{ " + ", ".join(f"{bits}'d{v % 2**bits}" for v in reversed(values)) + " }"


def _load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path,
    module_name: str = "",
) -> None:
    mod_name = f"{type}" + (f"_{id}" if id else "")
    design = factory.graph(
        attributes=attribute(**params), type=type, name=module_name or mod_name.lower()
    )
    build_dir = Path(path2save)
    build_dir.mkdir(parents=True, exist_ok=True)
    translate = Ir2Verilog()
    loader = ir.PluginLoader(translate)
    for plugin in packages:
        loader.load_from_package(plugin)
    for name, content in translate(design, Registry()):
        (build_dir / name).write_text("".join(content))
