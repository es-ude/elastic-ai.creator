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
def identity(impl: DataGraph, _: Registry) -> Iterable[Code]:
    for name in ("BITWIDTH_IN", "BITWIDTH_OUT", "NUM_INPUTS"):
        if impl.attributes[name] < 1:
            raise ValueError(f"{name} has to be at least 1")
    if impl.attributes["BITWIDTH_IN"] != impl.attributes["BITWIDTH_OUT"]:
        raise ValueError("BITWIDTH_OUT has to be equal to BITWIDTH_IN")
    package_path = "elasticai.creator_plugins.identity"
    path2file = "verilog/identity.v"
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
