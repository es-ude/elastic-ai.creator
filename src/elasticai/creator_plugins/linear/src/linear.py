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


def _check_num_mult(impl: DataGraph) -> None:
    size_input = impl.attributes["SIZE_INPUT"]
    num_mult = impl.attributes["NUM_MULT"]
    if not isinstance(size_input, int) or not isinstance(num_mult, int):
        raise TypeError("SIZE_INPUT and NUM_MULT have to be integers")
    if num_mult < 1 or size_input % num_mult != 0:
        raise ValueError(
            f"SIZE_INPUT ({size_input}) has to be divisible by NUM_MULT ({num_mult})"
        )


@type_handler_iterable()
def linear_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    _check_num_mult(impl)
    package_path = "elasticai.creator_plugins.linear"
    path2file = "verilog/linear_array.v"
    director = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_MULT")
        .parameter("BITS_SCALE_BIAS")
        .parameter("BITS_SCALE_DOUT")
        .parameter("SIZE_INPUT")
        .parameter("SIZE_OUTPUT")
    )
    if "BITS_OVERSIZE" in impl.attributes:
        director.localparam("BITS_OVERSIZE")
    template = (
        director.replace_instance_name(
            "LUTROM_WEIGHTS",
            str(impl.attributes.get("ROM_MODULE_WEIGHTS", "LUTROM_WEIGHTS")),
        )
        .replace_instance_name(
            "LUTROM_BIAS", str(impl.attributes.get("ROM_MODULE_BIAS", "LUTROM_BIAS"))
        )
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    code = list()
    code.append(
        (
            impl.name,
            template.substitute(
                module_name=impl.attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    )
    return code


@type_handler_iterable()
def linear_array_pipelined(impl: DataGraph, _: Registry) -> Iterable[Code]:
    package_path = "elasticai.creator_plugins.linear"
    path2file = "verilog/linear_array_pipelined.v"
    _check_num_mult(impl)

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_MULT")
        .parameter("BITS_SCALE_BIAS")
        .parameter("BITS_SCALE_DOUT")
        .parameter("SIZE_INPUT")
        .parameter("SIZE_OUTPUT")
        .replace_instance_name(
            "LINEAR_ARRAY", f"LINEAR_ARRAY_{impl.name.split('_')[-1]}"
        )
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


@type_handler_iterable()
def linear_bram(impl: DataGraph, _: Registry) -> Iterable[Code]:
    _check_num_mult(impl)
    package_path = "elasticai.creator_plugins.linear"
    path2file = "verilog/linear_bram.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_MULT")
        .parameter("BITS_SCALE_BIAS")
        .parameter("BITS_SCALE_DOUT")
        .parameter("SIZE_INPUT")
        .parameter("SIZE_OUTPUT")
        .parameter("BRAM_PATH")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )

    attributes = dict(impl.attributes)
    attributes["BRAM_PATH"] = f'"{attributes.get("BRAM_PATH", "")}"'
    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                module_name=impl.attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **attributes,
            ),
        )
    )
    return code


@type_handler_iterable()
def linear_bram_pipelined(impl: DataGraph, _: Registry) -> Iterable[Code]:
    _check_num_mult(impl)
    package_path = "elasticai.creator_plugins.linear"
    path2file = "verilog/linear_bram_pipelined.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_MULT")
        .parameter("BITS_SCALE_BIAS")
        .parameter("BITS_SCALE_DOUT")
        .parameter("SIZE_INPUT")
        .parameter("SIZE_OUTPUT")
        .replace_instance_name(
            "LINEAR_BRAM", impl.name.replace("_pipelined", "").upper()
        )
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
