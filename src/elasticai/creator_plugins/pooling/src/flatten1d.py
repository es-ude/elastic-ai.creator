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
def flatten1d(impl: DataGraph, _: Registry) -> Iterable[Code]:
    if impl.attributes["BITWIDTH_OUT"] > impl.attributes["BITWIDTH_IN"]:
        raise ValueError("BITWIDTH_OUT must not be larger than BITWIDTH_IN")
    package_path = "elasticai.creator_plugins.pooling"
    path2file = "verilog/flatten1d.v"
    _template = (
        TemplateDirector()
        .parameter("BITWIDTH_IN")
        .parameter("BITWIDTH_OUT")
        .parameter("NUM_INPUTS")
        .parameter("NUM_CHANNELS")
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
