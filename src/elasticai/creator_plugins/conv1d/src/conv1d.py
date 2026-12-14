from collections.abc import Iterable, Mapping
from datetime import datetime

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
    "LENGTH",
    "CH_IN",
    "CH_OUT",
    "KERNEL_SIZE",
    "STRIDE",
    "NUM_MULT",
    "BITS_SCALE_BIAS",
    "BITS_SCALE_DOUT",
)
_GROUPED_PARAMETERS = _PARAMETERS + ("GROUPS",)
_POINTWISE_PARAMETERS = tuple(
    name for name in _PARAMETERS if name not in ("KERNEL_SIZE", "STRIDE")
)
_POOL_PARAMETERS = ("POOL_MODE", "POOL_SIZE", "POOL_STEP")
_POOL_DEFAULTS = {"POOL_MODE": 0, "POOL_SIZE": 1, "POOL_STEP": 1}


def check_parameters(params: Mapping[str, object], kind: str = "conv") -> None:
    """Rejects configurations which the hardware cannot compute correctly.

    :param params: Parameters of the module
    :param kind: "conv" (also with GROUPS), "separable" (depthwise separable convolution) or
        "pointwise". The last two have no GROUPS, and NUM_MULT does not have to divide the windows
    """
    separable = kind != "conv"
    values: dict[str, int] = {}
    names = _POINTWISE_PARAMETERS if kind == "pointwise" else _PARAMETERS
    for name in names:
        value = params[name]
        if not isinstance(value, int):
            raise TypeError(f"{name} has to be an integer")
        values[name] = value
    if kind == "pointwise":
        values["KERNEL_SIZE"] = 1
        values["STRIDE"] = 1

    if values["BITWIDTH"] < 2:
        raise ValueError("BITWIDTH has to be at least 2")
    if values["CH_IN"] < 1 or values["CH_OUT"] < 1:
        raise ValueError("CH_IN and CH_OUT have to be at least 1")
    if not 1 <= values["KERNEL_SIZE"] <= values["LENGTH"]:
        raise ValueError("KERNEL_SIZE has to be between 1 and LENGTH")
    if values["STRIDE"] < 1:
        raise ValueError("STRIDE has to be at least 1")
    if separable:
        if "GROUPS" in params:
            raise ValueError("A depthwise separable convolution has no GROUPS")
        if values["NUM_MULT"] < 1:
            raise ValueError("NUM_MULT has to be at least 1")
        _check_scales(values)
        _check_pooling(params, values)
        return
    groups = params.get("GROUPS", 1)
    if not isinstance(groups, int):
        raise TypeError("GROUPS has to be an integer")
    if groups < 1:
        raise ValueError("GROUPS has to be at least 1")
    if values["CH_IN"] % groups != 0 or values["CH_OUT"] % groups != 0:
        raise ValueError(
            f"CH_IN ({values['CH_IN']}) and CH_OUT ({values['CH_OUT']}) have to be "
            f"divisible by GROUPS ({groups})"
        )
    size_window = values["CH_IN"] // groups * values["KERNEL_SIZE"]
    if values["NUM_MULT"] < 1 or size_window % values["NUM_MULT"] != 0:
        raise ValueError(
            f"(CH_IN / GROUPS) * KERNEL_SIZE ({size_window}) has to be divisible by "
            f"NUM_MULT ({values['NUM_MULT']})"
        )
    _check_scales(values)
    _check_pooling(params, values)


def _check_scales(values: Mapping[str, int]) -> None:
    for name in ("BITS_SCALE_BIAS", "BITS_SCALE_DOUT"):
        if not 0 <= values[name] < values["BITWIDTH"]:
            raise ValueError(f"{name} has to be between 0 and BITWIDTH - 1")


def _check_pooling(params: Mapping[str, object], values: Mapping[str, int]) -> None:
    mode = params.get("POOL_MODE", _POOL_DEFAULTS["POOL_MODE"])
    size = params.get("POOL_SIZE", _POOL_DEFAULTS["POOL_SIZE"])
    stride = params.get("POOL_STEP", size)
    if (
        not isinstance(mode, int)
        or not isinstance(size, int)
        or not isinstance(stride, int)
    ):
        raise TypeError("POOL_MODE, POOL_SIZE and POOL_STEP have to be integers")
    if mode not in (0, 1, 2):
        raise ValueError("POOL_MODE has to be 0 (none), 1 (maximum) or 2 (average)")
    if size < 1:
        raise ValueError("POOL_SIZE has to be at least 1")
    if stride < 1:
        raise ValueError("POOL_STEP has to be at least 1")
    if mode == 0:
        return
    length_out = (values["LENGTH"] - values["KERNEL_SIZE"]) // values["STRIDE"] + 1
    if size > length_out:
        raise ValueError(
            f"POOL_SIZE ({size}) has to be at most the output length ({length_out})"
        )
    if mode == 2 and size & (size - 1) != 0:
        raise ValueError("POOL_SIZE has to be a power of two for the average")


def _generate(
    impl: DataGraph,
    path2file: str,
    parameters: tuple[str, ...],
    localparams: tuple[str, ...],
    overrides: Mapping[str, object],
    kind: str = "conv",
    uses_rom: bool = False,
) -> Iterable[Code]:
    check_parameters(impl.attributes, kind)
    package_path = "elasticai.creator_plugins.conv1d"

    director = TemplateDirector()
    for name in parameters + _POOL_PARAMETERS:
        director.parameter(name)
    for name in localparams:
        if name in impl.attributes:
            director.localparam(name)
    if uses_rom:
        director.replace_instance_name(
            "LUTROM_WEIGHTS",
            str(impl.attributes.get("ROM_MODULE_WEIGHTS", "LUTROM_WEIGHTS")),
        )
        director.replace_instance_name(
            "LUTROM_BIAS", str(impl.attributes.get("ROM_MODULE_BIAS", "LUTROM_BIAS"))
        )
    template = (
        director.add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )

    values = _POOL_DEFAULTS | dict(impl.attributes) | dict(overrides)
    if "POOL_STEP" not in impl.attributes and "POOL_STEP" not in overrides:
        values["POOL_STEP"] = values["POOL_SIZE"]
    return [
        (
            impl.name,
            template.substitute(
                module_name=impl.attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **values,
            ),
        )
    ]


@type_handler_iterable()
def conv1d_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/conv1d_array.v",
        _PARAMETERS,
        ("BITS_OVERSIZE",),
        {},
        uses_rom=True,
    )


@type_handler_iterable()
def conv1d_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/conv1d_bram.v",
        _PARAMETERS + ("BRAM_PATH",),
        ("BITS_OVERSIZE",),
        {"BRAM_PATH": f'"{impl.attributes.get("BRAM_PATH", "")}"'},
    )


@type_handler_iterable()
def grouped_conv1d_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/grouped_conv1d_array.v",
        _GROUPED_PARAMETERS,
        ("BITS_OVERSIZE",),
        {},
        uses_rom=True,
    )


@type_handler_iterable()
def grouped_conv1d_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/grouped_conv1d_bram.v",
        _GROUPED_PARAMETERS + ("BRAM_PATH",),
        ("BITS_OVERSIZE",),
        {"BRAM_PATH": f'"{impl.attributes.get("BRAM_PATH", "")}"'},
    )


@type_handler_iterable()
def dwsep_conv1d_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/dwsep_conv1d_array.v",
        _PARAMETERS,
        ("BITS_OVERSIZE",),
        {},
        kind="separable",
        uses_rom=True,
    )


@type_handler_iterable()
def dwsep_conv1d_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/dwsep_conv1d_bram.v",
        _PARAMETERS + ("BRAM_PATH",),
        ("BITS_OVERSIZE",),
        {"BRAM_PATH": f'"{impl.attributes.get("BRAM_PATH", "")}"'},
        kind="separable",
    )


@type_handler_iterable()
def pointwise_conv1d_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/pointwise_conv1d_array.v",
        _POINTWISE_PARAMETERS,
        ("BITS_OVERSIZE",),
        {},
        kind="pointwise",
        uses_rom=True,
    )


@type_handler_iterable()
def pointwise_conv1d_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    return _generate(
        impl,
        "verilog/pointwise_conv1d_bram.v",
        _POINTWISE_PARAMETERS + ("BRAM_PATH",),
        ("BITS_OVERSIZE",),
        {"BRAM_PATH": f'"{impl.attributes.get("BRAM_PATH", "")}"'},
        kind="pointwise",
    )
