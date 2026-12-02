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
_DEFAULTS = {"NUM_PARALLEL_A": 1, "ALIGNED_A": 0, "NUM_PARALLEL_B": 1, "ALIGNED_B": 0}


@type_handler_iterable()
def lutrom_dual_port(impl: DataGraph, _: Registry) -> Iterable[Code]:
    package_path = "elasticai.creator_plugins.bram"
    path2file = "verilog/lutrom_dual_port.v"
    global _template
    if _template is None:
        _template = (
            TemplateDirector()
            .parameter("BITWIDTH")
            .parameter("ROMWIDTH")
            .parameter("NUM_PARALLEL_A")
            .parameter("ALIGNED_A")
            .parameter("NUM_PARALLEL_B")
            .parameter("ALIGNED_B")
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
                **(_DEFAULTS | dict(impl.attributes)),
            ),
        )
    )
    return code
