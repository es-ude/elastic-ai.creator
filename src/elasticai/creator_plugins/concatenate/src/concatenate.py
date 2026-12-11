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
def concatenate(impl: DataGraph, _: Registry) -> Iterable[Code]:
    for name in ("NUM_CHANNELS", "NUM_INPUTS_A", "NUM_INPUTS_B"):
        if impl.attributes[name] < 1:
            raise ValueError(f"{name} has to be at least 1")
    package_path = "elasticai.creator_plugins.concatenate"
    path2file = "verilog/concatenate.v"
    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_CHANNELS")
        .parameter("NUM_INPUTS_A")
        .parameter("NUM_INPUTS_B")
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
