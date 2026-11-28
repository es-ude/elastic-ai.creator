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
def mac_delta_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    package_path = "elasticai.creator_plugins.mac_delta"
    path2file = "verilog/mac_delta_bram.v"
    global _template
    if _template is None:
        _template = (
            TemplateDirector()
            .parameter("INPUT_BITWIDTH")
            .parameter("INPUT_RAMWIDTH")
            .parameter("INPUT_DELTAWIDTH")
            .parameter("INPUT_NUM_DATA")
            .parameter("NUM_MULT_PARALLEL")
            .parameter("DELTA_MODE")
            .parameter("INDEX_BITWIDTH")
            .parameter("INDEX_WEIGHTS_START")
            .set_prototype("\n".join(read_text(package_path, path2file)))
            .build()
        )
    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    )
    return code
