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
def mac_core_seq(impl: DataGraph, _: Registry) -> Iterable[Code]:
    package_path = "elasticai.creator_plugins.mac"
    path2file = "verilog/mac_core_seq.v"
    global _template
    if _template is None:
        _template = (
            TemplateDirector()
            .parameter("BITWIDTH")
            .parameter("NUM_MULT")
            .parameter("BITS_OVERSIZE")
            .parameter("BITS_SCALE_BIAS")
            .parameter("BITS_SCALE_DOUT")
            .set_prototype("\n".join(read_text(package_path, path2file)))
            .build()
        )
    return [
        (
            impl.name,
            _template.substitute(
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    ]
