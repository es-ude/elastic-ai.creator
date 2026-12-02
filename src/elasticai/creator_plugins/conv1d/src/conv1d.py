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
_LOCALPARAMS = ("BITS_OVERSIZE", "BIAS", "WEIGHTS")
_DEFAULTS = {"BITS_OVERSIZE": "$clog2(SIZE_WINDOW + 1)"}


def check_parameters(params: Mapping[str, object]) -> None:
    """Rejects configurations which the hardware cannot compute correctly."""
    values: dict[str, int] = {}
    for name in _PARAMETERS:
        value = params[name]
        if not isinstance(value, int):
            raise TypeError(f"{name} has to be an integer")
        values[name] = value

    if values["BITWIDTH"] < 2:
        raise ValueError("BITWIDTH has to be at least 2")
    if values["CH_IN"] < 1 or values["CH_OUT"] < 1:
        raise ValueError("CH_IN and CH_OUT have to be at least 1")
    if not 1 <= values["KERNEL_SIZE"] <= values["LENGTH"]:
        raise ValueError("KERNEL_SIZE has to be between 1 and LENGTH")
    if values["STRIDE"] < 1:
        raise ValueError("STRIDE has to be at least 1")
    size_window = values["CH_IN"] * values["KERNEL_SIZE"]
    if values["NUM_MULT"] < 1 or size_window % values["NUM_MULT"] != 0:
        raise ValueError(
            f"CH_IN * KERNEL_SIZE ({size_window}) has to be divisible by "
            f"NUM_MULT ({values['NUM_MULT']})"
        )
    for name in ("BITS_SCALE_BIAS", "BITS_SCALE_DOUT"):
        if not 0 <= values[name] < values["BITWIDTH"]:
            raise ValueError(f"{name} has to be between 0 and BITWIDTH - 1")


@type_handler_iterable()
def conv1d_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    check_parameters(impl.attributes)
    package_path = "elasticai.creator_plugins.conv1d"
    path2file = "verilog/conv1d_array.v"

    director = TemplateDirector()
    for name in _PARAMETERS:
        director.parameter(name)
    for name in _LOCALPARAMS:
        director.localparam(name)
    template = (
        director.add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )

    return [
        (
            impl.name,
            template.substitute(
                module_name=impl.attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **(_DEFAULTS | dict(impl.attributes)),
            ),
        )
    ]
