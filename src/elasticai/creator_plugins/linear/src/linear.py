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

# Without BITS_OVERSIZE the accumulator is sized for the worst case.
_DEFAULTS = {"BITS_OVERSIZE": "$clog2(SIZE_INPUT + 1)"}


def _check_num_mult(impl: DataGraph) -> None:
    """The MAC processes the inputs of one neuron in chunks of NUM_MULT values."""
    size_input = impl.attributes["SIZE_INPUT"]
    num_mult = impl.attributes["NUM_MULT"]
    if not isinstance(size_input, int) or not isinstance(num_mult, int):
        raise TypeError("SIZE_INPUT and NUM_MULT have to be integers")
    if num_mult < 1 or size_input % num_mult != 0:
        raise ValueError(
            f"SIZE_INPUT ({size_input}) has to be divisible by NUM_MULT ({num_mult})"
        )


def _check_bram_num_mult(impl: DataGraph) -> None:
    """Each port of the dual port BRAM feeds one multiplier."""
    _check_num_mult(impl)
    num_mult = impl.attributes["NUM_MULT"]
    if isinstance(num_mult, int) and num_mult > 2:
        raise ValueError(f"LINEAR_BRAM supports NUM_MULT 1 or 2, got {num_mult}")


@type_handler_iterable()
def linear_array(impl: DataGraph, _: Registry) -> Iterable[Code]:
    """Weights and bias are read from the LUTROM_DUAL module ROM_MODULE.

    Without ROM_MODULE the template name LUTROM_DUAL is kept.
    """
    _check_num_mult(impl)
    package_path = "elasticai.creator_plugins.linear"
    path2file = "verilog/linear_array.v"
    template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_MULT")
        .parameter("BITS_SCALE_BIAS")
        .parameter("BITS_SCALE_DOUT")
        .parameter("SIZE_INPUT")
        .parameter("SIZE_OUTPUT")
        .localparam("BITS_OVERSIZE")
        .replace_instance_name(
            "LUTROM_DUAL", str(impl.attributes.get("ROM_MODULE", "LUTROM_DUAL"))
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
                **(_DEFAULTS | dict(impl.attributes)),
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
    """Weights and bias are read from one dual port BRAM.

    It is preloaded from BRAM_PATH and can also be written through the PARAM_*
    ports of the module. Each port of the BRAM feeds one multiplier, so
    NUM_MULT is limited to 2.
    """
    _check_bram_num_mult(impl)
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
    """LINEAR_BRAM with an output register, needs linear_bram with the same id."""
    _check_bram_num_mult(impl)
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
