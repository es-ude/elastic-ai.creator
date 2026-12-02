from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime

from elasticai.creator.file_generation.resource_utils import read_text
from elasticai.creator.hdl_ir import DataGraph
from elasticai.creator.ir2verilog import (
    Code,
    Registry,
    TemplateDirector,
    type_handler_iterable,
)

MAX_BITS = 30

_PARAMETERS = (
    "BITWIDTH_IN",
    "BITWIDTH_OUT",
    "NUM_INPUTS",
    "NUM_ROWS",
    "BITS_EXP",
    "BITS_RECIP",
    "RECIP_ADDR",
    "SHIFT",
    "Z_Y",
)


def multiplier_bits(bits_exp: int, bits_recip: int) -> int:
    """Bitwidth of the multiplier MULT_UNSIGNED."""
    return max(bits_exp, bits_recip)


def computation_cycles(num_inputs: int, num_rows: int) -> int:
    """Number of clock cycles of one run."""
    return num_rows * (3 * num_inputs + 1)


def recip_table(recip_addr: int, scale: int) -> list[int]:
    """Rounded up values of scale / (1 + f) for f = 0, 2^-recip_addr, ...

    The values are rounded up, so the reciprocal of a power of two is exact.
    """
    size = 2**recip_addr
    return [(scale * size + size + idx - 1) // (size + idx) for idx in range(size)]


def check_parameters(params: Mapping[str, object]) -> None:
    """Rejects configurations which the hardware cannot compute correctly."""
    values: dict[str, int] = {}
    for name in _PARAMETERS:
        value = params[name]
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} has to be an integer")
        values[name] = value

    for name in ("BITWIDTH_IN", "BITWIDTH_OUT"):
        if not 2 <= values[name] <= MAX_BITS:
            raise ValueError(f"{name} has to be between 2 and {MAX_BITS}")
    for name in ("NUM_INPUTS", "NUM_ROWS", "BITS_EXP", "BITS_RECIP", "RECIP_ADDR"):
        if values[name] < 1:
            raise ValueError(f"{name} has to be at least 1")
    if values["SHIFT"] < 0:
        raise ValueError("SHIFT has to be at least 0")
    if multiplier_bits(values["BITS_EXP"], values["BITS_RECIP"]) > MAX_BITS:
        raise ValueError(f"BITS_EXP and BITS_RECIP have to be at most {MAX_BITS}")
    limit = 2 ** (values["BITWIDTH_OUT"] - 1)
    if not -limit <= values["Z_Y"] < limit:
        raise ValueError(f"Z_Y has to be between {-limit} and {limit - 1}")

    for name, bits_name in (("LUT_EXP", "BITS_EXP"), ("LUT_RECIP", "BITS_RECIP")):
        table = params[name]
        if not isinstance(table, Sequence) or isinstance(table, str):
            raise TypeError(f"{name} has to be a sequence of integers")
        maximum = 2 ** values[bits_name]
        for entry in table:
            if not isinstance(entry, int) or isinstance(entry, bool):
                raise TypeError(f"{name} has to contain integers")
            if not 0 <= entry < maximum:
                raise ValueError(f"The entries of {name} have to fit into {bits_name}")
    lut_exp = params["LUT_EXP"]
    assert isinstance(lut_exp, Sequence)
    if not 1 <= len(lut_exp) <= 2 ** values["BITWIDTH_IN"]:
        raise ValueError("LUT_EXP needs between 1 and 2^BITWIDTH_IN entries")
    if lut_exp[0] == 0:
        raise ValueError("LUT_EXP[0] has to be larger than 0, so the sum is never 0")
    lut_recip = params["LUT_RECIP"]
    assert isinstance(lut_recip, Sequence)
    if len(lut_recip) != 2 ** values["RECIP_ADDR"]:
        raise ValueError("LUT_RECIP needs 2^RECIP_ADDR entries")


def table_to_verilog(values: Sequence[int], bits: int) -> str:
    """Concatenation with entry 0 at the LSB."""
    return "{ " + ", ".join(f"{bits}'d{value}" for value in reversed(values)) + " }"


@type_handler_iterable()
def softmax(impl: DataGraph, _: Registry) -> Iterable[Code]:
    attributes = dict(impl.attributes)
    check_parameters(attributes)
    director = TemplateDirector()
    for name in _PARAMETERS:
        director.parameter(name)
    for name in ("NUM_LUT", "LUT_EXP", "LUT_RECIP"):
        director.localparam(name)
    template = (
        director.add_module_name()
        .set_prototype(
            "\n".join(
                read_text("elasticai.creator_plugins.softmax", "verilog/softmax.v")
            )
        )
        .build()
    )
    tables = {
        "NUM_LUT": len(attributes["LUT_EXP"]),
        "LUT_EXP": table_to_verilog(attributes["LUT_EXP"], attributes["BITS_EXP"]),
        "LUT_RECIP": table_to_verilog(
            attributes["LUT_RECIP"], attributes["BITS_RECIP"]
        ),
    }
    return [
        (
            impl.name,
            template.substitute(
                module_name=attributes["name"].upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **(attributes | tables),
            ),
        )
    ]
