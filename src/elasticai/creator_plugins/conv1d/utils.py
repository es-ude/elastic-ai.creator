from pathlib import Path
from typing import Any

from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator_plugins.linear.utils import _load_and_plugin
from elasticai.creator_plugins.mac.utils import load_and_plugin as load_and_plugin_mac
from elasticai.creator_plugins.mac.utils import mac_core_parameters


def build_parameter_memory(
    weights: list[list[list[int]]], bias: list[int], bitwidth: int, num_mult: int
) -> list[int]:
    """Words of the BRAM of CONV1D_BRAM as unsigned integers in address order.

    :param weights: Weights as [CH_OUT][CH_IN][KERNEL_SIZE]
    :param bias: One bias value per output channel
    :param bitwidth: Bitwidth of a single value
    :param num_mult: Number of multipliers, each word holds num_mult weights and
        the weight of multiplier k sits at bits [k * bitwidth +: bitwidth]
    :return: The weight words of all output channels followed by one word per bias.
        As for WEIGHTS and BIAS of CONV1D_ARRAY, the last value comes first in hardware.
    """
    minimum, maximum = -(1 << (bitwidth - 1)), (1 << (bitwidth - 1)) - 1

    def to_word(value: int) -> int:
        if not minimum <= value <= maximum:
            raise ValueError(f"Value {value} does not fit into {bitwidth} bits")
        return value & ((1 << bitwidth) - 1)

    if len(weights) != len(bias):
        raise ValueError("weights and bias need one entry per output channel")
    flat = [
        to_word(v)
        for channel in reversed(weights)
        for kernel in reversed(channel)
        for v in reversed(kernel)
    ]
    if len(flat) % num_mult != 0:
        raise ValueError("CH_IN * KERNEL_SIZE has to be divisible by num_mult")
    words = [
        sum(flat[i + k] << (k * bitwidth) for k in range(num_mult))
        for i in range(0, len(flat), num_mult)
    ]
    return words + [to_word(value) for value in reversed(bias)]


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_build() / "build",
    path2shared: str | Path | None = None,
    use_lut_mult: bool = False,
) -> None:
    """Writes the convolution layer together with its MAC core and multiplier.

    :param type: Type of the convolution layer: conv1d_array or conv1d_bram
    :param id: Identifier, the files and modules carry it as suffix
    :param params: Parameters of the module
    :param packages: Plugin packages which provide the type, e.g. ["conv1d"]
    :param path2save: Folder of the generated files
    :param path2shared: Folder for the MAC core and the multiplier, which are the
        same for all layers (default: path2save)
    :param use_lut_mult: False: the multipliers use the DSP slices (mult_dsp_signed), True:
        only logic cells (mult_lut_signed, ADDER_FULL and ADDER_HALF are written with it)
    """
    multiplier = "mult_lut_signed" if use_lut_mult else "mult_dsp_signed"
    load_and_plugin_mac(
        type=type,
        id=id,
        params={"STRIDE": 1} | params,
        packages=packages,
        path2save=path2save,
    )
    if type == "conv1d_bram":
        num_words = params["CH_OUT"] * (
            params["CH_IN"] * params["KERNEL_SIZE"] // params["NUM_MULT"] + 1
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
            path2save=path2save if path2shared is None else path2shared,
            module_name="bram_dual",
        )
    load_and_plugin_mac(
        type=multiplier,
        id="",
        params={"BITWIDTH": params["BITWIDTH"]},
        packages=["multipliers"] + (["adders"] if "lut" in multiplier else []),
        path2save=path2save if path2shared is None else path2shared,
    )
    load_and_plugin_mac(
        type="mac_core",
        id="",
        params=mac_core_parameters(params),
        packages=["mac"],
        path2save=path2save if path2shared is None else path2shared,
    )
