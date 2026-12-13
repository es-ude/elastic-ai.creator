from collections.abc import Iterable
from datetime import datetime

from elasticai.creator.file_generation.resource_utils import read_text
from elasticai.creator.hdl_ir import DataGraph
from elasticai.creator.ir2verilog import (
    Code,
    Registry,
    TemplateDirector,
    type_handler_iterable,
)


@type_handler_iterable()
def avgpooling1d(impl: DataGraph, _: Registry) -> Iterable[Code]:
    kernel = impl.attributes["KERNEL_SIZE"]
    if not 1 <= kernel <= impl.attributes["NUM_INPUTS"]:
        raise ValueError("KERNEL_SIZE has to be between 1 and NUM_INPUTS")
    if impl.attributes["STRIDE"] < 1:
        raise ValueError("STRIDE has to be at least 1")
    if kernel & (kernel - 1) != 0:
        raise ValueError("KERNEL_SIZE has to be a power of two")
    package_path = "elasticai.creator_plugins.pooling"
    path2file = "verilog/avgpooling1d.v"
    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_INPUTS")
        .parameter("NUM_CHANNELS")
        .parameter("KERNEL_SIZE")
        .parameter("STRIDE")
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
                **impl.attributes,
            ),
        )
    )
    return code
