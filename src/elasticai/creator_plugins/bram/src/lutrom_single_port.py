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

_template = None


@type_handler_iterable()
def lutrom_single_port(impl: DataGraph, _: Registry) -> Iterable[Code]:
    package_path = "elasticai.creator_plugins.bram"
    path2file = "verilog/lutrom_single_port.v"
    global _template
    if _template is None:
        _template = (
            TemplateDirector()
            .parameter("BITWIDTH")
            .parameter("ROMWIDTH")
            .parameter("NUM_PARALLEL")
            .parameter("ALIGNED")
            .localparam("LUTROM_DATA")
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
                **({"NUM_PARALLEL": 1, "ALIGNED": 0} | dict(impl.attributes)),
            ),
        )
    )
    return code
