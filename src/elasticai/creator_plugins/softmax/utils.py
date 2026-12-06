from pathlib import Path
from typing import Any

import elasticai.creator.ir2verilog as ir
from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator.ir import Registry, attribute
from elasticai.creator.ir2verilog import Ir2Verilog, factory

from .src.softmax import multiplier_bits


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    use_lut_mult: bool = False,
    path2shared: str | Path | None = None,
) -> None:
    """Writes the softmax module together with its multiplier.

    :param type: softmax
    :param id: Identifier, the files and modules carry it as suffix
    :param params: Parameters of the module
    :param packages: Plugin packages which provide the type, e.g. ["softmax"]
    :param path2save: Folder of the generated files
    :param use_lut_mult:  False: the multiplier uses the DSP slices (mult_dsp_unsigned),
        True: only logic cells (mult_lut_unsigned), e.g. for FPGAs without multipliers.
        The LUT version also writes ADDER_FULL and ADDER_HALF.
    :param path2shared: Folder for the multiplier and the adders, which are the
        same for all layers (default: path2save)
    """
    multiplier = "mult_lut_unsigned" if use_lut_mult else "mult_dsp_unsigned"
    _load_and_plugin(type, id, params, packages, path2save)
    _load_and_plugin(
        type=multiplier,
        id="",
        params={"BITWIDTH": multiplier_bits(params["BITS_EXP"], params["BITS_RECIP"])},
        packages=["multipliers"]
        + (["adders"] if multiplier == "mult_lut_unsigned" else []),
        path2save=path2save if path2shared is None else path2shared,
    )


def _load_and_plugin(
    type: str, id: str, params: dict[str, Any], packages: list, path2save: str | Path
) -> None:
    mod_name = f"{type}" + (f"_{id}" if id else "")
    design = factory.graph(
        attributes=attribute(**params), type=type, name=mod_name.lower()
    )
    build_dir = Path(path2save)
    build_dir.mkdir(parents=True, exist_ok=True)
    translate = Ir2Verilog()
    loader = ir.PluginLoader(translate)
    for plugin in packages:
        loader.load_from_package(plugin)
    for name, content in translate(design, Registry()):
        (build_dir / name).write_text("".join(content))
