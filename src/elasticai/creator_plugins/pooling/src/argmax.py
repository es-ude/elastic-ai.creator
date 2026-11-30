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
def argmax(impl: DataGraph, _: Registry) -> Iterable[Code]:
    min_bitwidth = max(1, (impl.attributes["NUM_INPUTS"] - 1).bit_length())
    if impl.attributes["BITWIDTH_OUT"] < min_bitwidth:
        raise ValueError(f"BITWIDTH_OUT has to be at least {min_bitwidth}")
    package_path = "elasticai.creator_plugins.pooling"
    path2file = "verilog/argmax.v"
    _template = (
        TemplateDirector()
        .parameter("BITWIDTH_IN")
        .parameter("BITWIDTH_OUT")
        .parameter("NUM_INPUTS")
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
