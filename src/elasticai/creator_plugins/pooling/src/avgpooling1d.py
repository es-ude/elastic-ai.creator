from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from elasticai.creator.file_generation.resource_utils import read_text
from elasticai.creator.hdl_ir import DataGraph
from elasticai.creator.ir2verilog import (
    Code,
    Registry,
    TemplateDirector,
    type_handler_iterable,
)


def _check_parameters(params: Mapping[str, Any]) -> None:
    def check(name: str, lower: int, upper: int) -> None:
        if not lower <= params[name] <= upper:
            raise ValueError(f"{name} has to be between {lower} and {upper}")

    check("NUM_INPUTS", 1, 2**31 - 1)
    check("KERNEL_SIZE", 1, params["NUM_INPUTS"])
    check("STRIDE", 1, 2**31 - 1)
    # The zero points have to be representable in the corresponding data width
    for name, bitwidth in (("Z_X", "BITWIDTH_IN"), ("Z_Y", "BITWIDTH_OUT")):
        limit = 2 ** (params[bitwidth] - 1)
        check(name, -limit, limit - 1)
    check("M_Q", 0, 2**31 - 2)
    check("M_Q_SHIFT", 0, 62)


@type_handler_iterable()
def avgpooling1d(impl: DataGraph, _: Registry) -> Iterable[Code]:
    kernel_size = impl.attributes.get("KERNEL_SIZE", impl.attributes["NUM_INPUTS"])
    attributes = {"KERNEL_SIZE": kernel_size, "STRIDE": kernel_size} | dict(
        impl.attributes
    )
    _check_parameters(attributes)
    package_path = "elasticai.creator_plugins.pooling"
    path2file = "verilog/avgpooling1d.v"
    _template = (
        TemplateDirector()
        .parameter("BITWIDTH_IN")
        .parameter("BITWIDTH_OUT")
        .parameter("NUM_INPUTS")
        .parameter("NUM_CHANNELS")
        .parameter("KERNEL_SIZE")
        .parameter("STRIDE")
        .parameter("Z_X")
        .parameter("Z_Y")
        .parameter("M_Q")
        .parameter("M_Q_SHIFT")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                module_name=impl.attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **attributes,
            ),
        )
    )
    return code
