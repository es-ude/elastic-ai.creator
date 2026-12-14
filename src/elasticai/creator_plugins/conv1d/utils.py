from pathlib import Path
from typing import Any

from elasticai.creator.file_generation import find_project_root as get_path_to_build
from elasticai.creator_plugins.linear.utils import _load_and_plugin
from elasticai.creator_plugins.mac.utils import load_and_plugin as load_and_plugin_mac
from elasticai.creator_plugins.mac.utils import mac_core_parameters


def _to_word(value: int, bitwidth: int) -> int:
    minimum, maximum = -(1 << (bitwidth - 1)), (1 << (bitwidth - 1)) - 1
    if not minimum <= value <= maximum:
        raise ValueError(f"Value {value} does not fit into {bitwidth} bits")
    return value & ((1 << bitwidth) - 1)


def _pack(flat: list[int], bitwidth: int, num_mult: int) -> list[int]:
    return [
        sum(flat[i + k] << (k * bitwidth) for k in range(num_mult))
        for i in range(0, len(flat), num_mult)
    ]


def build_parameter_memory(
    weights: list[list[list[int]]], bias: list[int], bitwidth: int, num_mult: int
) -> list[int]:
    """Words of the BRAM of CONV1D_BRAM and GROUPED_CONV1D_BRAM as unsigned integers in address order.

    :param weights: Weights as [CH_OUT][CH_IN / GROUPS][KERNEL_SIZE]
    :param bias: One bias value per output channel
    :param bitwidth: Bitwidth of a single value
    :param num_mult: Number of multipliers, each word holds num_mult weights and
        the weight of multiplier k sits at bits [k * bitwidth +: bitwidth]
    :return: The weight words of all output channels followed by one word per bias.
        As for WEIGHTS and BIAS of CONV1D_ARRAY, the last value comes first in hardware.
    """
    if len(weights) != len(bias):
        raise ValueError("weights and bias need one entry per output channel")
    flat = [
        _to_word(v, bitwidth)
        for channel in reversed(weights)
        for kernel in reversed(channel)
        for v in reversed(kernel)
    ]
    if len(flat) % num_mult != 0:
        raise ValueError("CH_IN * KERNEL_SIZE has to be divisible by num_mult")
    return _pack(flat, bitwidth, num_mult) + [
        _to_word(v, bitwidth) for v in reversed(bias)
    ]


def separable_weights_in_hardware_order(
    depthwise: list[list[int]], pointwise: list[list[int]], num_mult: int
) -> list[int]:
    """Weights of DWSEP_CONV1D_ARRAY and DWSEP_CONV1D_BRAM in the order of their use.

    :param depthwise: Kernels of the depthwise convolution as [CH_IN][KERNEL_SIZE]
    :param pointwise: Weights of the pointwise convolution as [CH_OUT][CH_IN]
    :param num_mult: Number of multipliers, the weights of each window are padded with
        zeros to a multiple of it
    :return: The depthwise weights of all channels followed by the pointwise weights of all
        output channels. The first element belongs to the multiplier 0 of the first computation,
        the last channel and the last weight of the software layer come first.
    """
    flat: list[int] = []
    for window in [*reversed(depthwise), *reversed(pointwise)]:
        values = list(reversed(window))
        flat.extend(values + [0] * (-len(values) % num_mult))
    return flat


def pointwise_weights_in_hardware_order(
    weights: list[list[int]], num_mult: int
) -> list[int]:
    """Weights of POINTWISE_CONV1D_ARRAY and POINTWISE_CONV1D_BRAM in the order of their use.

    :param weights: Weights as [CH_OUT][CH_IN]
    :param num_mult: Number of multipliers, the weights of each output channel are padded
        with zeros to a multiple of it
    :return: The weights of all output channels, the last channel and its last weight of the
        software layer come first.
    """
    return separable_weights_in_hardware_order([], weights, num_mult)


def build_pointwise_parameter_memory(
    weights: list[list[int]], bias: list[int], bitwidth: int, num_mult: int
) -> list[int]:
    """Words of the BRAM of POINTWISE_CONV1D_BRAM as unsigned integers in address order.

    :param weights: Weights as [CH_OUT][CH_IN]
    :param bias: One bias value per output channel
    :param bitwidth: Bitwidth of a single value
    :param num_mult: Number of multipliers, each word holds num_mult weights
    :return: The weight words of all output channels followed by one word per bias.
    """
    return build_separable_parameter_memory([], [], weights, bias, bitwidth, num_mult)


def build_separable_parameter_memory(
    depthwise: list[list[int]],
    depthwise_bias: list[int],
    pointwise: list[list[int]],
    pointwise_bias: list[int],
    bitwidth: int,
    num_mult: int,
) -> list[int]:
    """Words of the BRAM of DWSEP_CONV1D_BRAM as unsigned integers in address order.

    :param depthwise: Kernels of the depthwise convolution as [CH_IN][KERNEL_SIZE]
    :param depthwise_bias: One bias value per input channel
    :param pointwise: Weights of the pointwise convolution as [CH_OUT][CH_IN]
    :param pointwise_bias: One bias value per output channel
    :param bitwidth: Bitwidth of a single value
    :param num_mult: Number of multipliers, each word holds num_mult weights
    :return: The weight words (depthwise, then pointwise) followed by one word per bias
        (depthwise channels, then output channels), see separable_weights_in_hardware_order.
    """
    if len(depthwise) != len(depthwise_bias) or len(pointwise) != len(pointwise_bias):
        raise ValueError("weights and bias need one entry per channel")
    flat = [
        _to_word(v, bitwidth)
        for v in separable_weights_in_hardware_order(depthwise, pointwise, num_mult)
    ]
    bias = [*reversed(depthwise_bias), *reversed(pointwise_bias)]
    return _pack(flat, bitwidth, num_mult) + [_to_word(v, bitwidth) for v in bias]


_ARRAY_TYPES = (
    "conv1d_array",
    "grouped_conv1d_array",
    "dwsep_conv1d_array",
    "pointwise_conv1d_array",
)


def rom_sizes(type: str, params: dict[str, Any]) -> tuple[int, int]:
    """Number of values in the weights ROM and in the bias ROM of an array layer.

    The weights ROM holds the weights in the order of use, the weights of each window padded with
    zeros to a multiple of NUM_MULT (see separable_weights_in_hardware_order).

    :param type: conv1d_array, grouped_conv1d_array, dwsep_conv1d_array or pointwise_conv1d_array
    :param params: Parameters of the module
    :return: (values of the weights ROM, values of the bias ROM)
    """
    num_mult = params["NUM_MULT"]
    ch_in, ch_out = params["CH_IN"], params["CH_OUT"]
    if type == "pointwise_conv1d_array":
        return ch_out * -(-ch_in // num_mult) * num_mult, ch_out
    if type == "dwsep_conv1d_array":
        chunks_depthwise = -(-params["KERNEL_SIZE"] // num_mult)
        chunks_pointwise = -(-ch_in // num_mult)
        words = ch_in * chunks_depthwise + ch_out * chunks_pointwise
        return words * num_mult, ch_in + ch_out
    window = ch_in // params.get("GROUPS", 1) * params["KERNEL_SIZE"]
    return ch_out * window, ch_out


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

    For the array types the weights (in the order of use, read word-wise with NUM_MULT values) and
    the bias (one value per output channel, for dwsep first the ones of the depthwise convolution) go
    into two LUTROM_SINGLE modules, lutrom_single_port_<id>_weights and lutrom_single_port_<id>_bias,
    which are written to path2save (as for LINEAR_ARRAY).

    :param type: Type of the convolution layer: conv1d_array, conv1d_bram,
        grouped_conv1d_array, grouped_conv1d_bram, dwsep_conv1d_array, dwsep_conv1d_bram,
        pointwise_conv1d_array or pointwise_conv1d_bram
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
    if type in _ARRAY_TYPES and "WEIGHTS" in params:
        num_weights, num_bias = rom_sizes(type, params)
        weights_id, bias_id = f"{id}_weights", f"{id}_bias"
        for rom_id, rom_params in (
            (
                weights_id,
                {
                    "ROMWIDTH": num_weights,
                    "NUM_PARALLEL": params["NUM_MULT"],
                    "ALIGNED": 1,
                    "LUTROM_DATA": params["WEIGHTS"],
                },
            ),
            (
                bias_id,
                {
                    "ROMWIDTH": num_bias,
                    "NUM_PARALLEL": 1,
                    "ALIGNED": 0,
                    "LUTROM_DATA": params["BIAS"],
                },
            ),
        ):
            _load_and_plugin(
                type="lutrom_single_port",
                id=rom_id,
                params={"BITWIDTH": params["BITWIDTH"]} | rom_params,
                packages=["bram"],
                path2save=path2save,
            )
        params = {k: v for k, v in params.items() if k not in ("WEIGHTS", "BIAS")} | {
            "ROM_MODULE_WEIGHTS": f"lutrom_single_port_{weights_id}".upper(),
            "ROM_MODULE_BIAS": f"lutrom_single_port_{bias_id}".upper(),
        }
    load_and_plugin_mac(
        type=type,
        id=id,
        params=({"STRIDE": 1} if "pointwise" not in type else {}) | params,
        packages=packages,
        path2save=path2save,
    )
    if type in (
        "conv1d_bram",
        "grouped_conv1d_bram",
        "dwsep_conv1d_bram",
        "pointwise_conv1d_bram",
    ):
        if type == "pointwise_conv1d_bram":
            num_mult = params["NUM_MULT"]
            num_words = params["CH_OUT"] * (-(-params["CH_IN"] // num_mult) + 1)
        elif type == "dwsep_conv1d_bram":
            num_mult = params["NUM_MULT"]
            num_words = (
                params["CH_IN"] * -(-params["KERNEL_SIZE"] // num_mult)
                + params["CH_OUT"] * -(-params["CH_IN"] // num_mult)
                + params["CH_IN"]
                + params["CH_OUT"]
            )
        else:
            size_window = (
                params["CH_IN"] // params.get("GROUPS", 1) * params["KERNEL_SIZE"]
            )
            num_words = params["CH_OUT"] * (size_window // params["NUM_MULT"] + 1)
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
