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

_OPTIONAL = (
    "NUM_PARALLEL_A",
    "ALIGNED_A",
    "NUM_PARALLEL_B",
    "ALIGNED_B",
    "CHUNK_WORDS",
)


@type_handler_iterable()
def lutrom_dual_port(impl: DataGraph, _: Registry) -> Iterable[Code]:
    package_path = "elasticai.creator_plugins.bram"
    path2file = "verilog/lutrom_dual_port.v"
    director = TemplateDirector().parameter("BITWIDTH").parameter("ROMWIDTH")
    for name in _OPTIONAL:
        if name in impl.attributes:
            director.parameter(name)
    template = (
        director.localparam("LUTROM_DATA")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    return [
        (
            impl.name,
            template.substitute(
                module_name=impl.attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    ]
