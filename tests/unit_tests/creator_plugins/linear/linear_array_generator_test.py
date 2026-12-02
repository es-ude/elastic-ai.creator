import re

import pytest


@pytest.mark.parametrize(
    "extra_params, expected",
    [
        ({}, "$clog2(SIZE_INPUT + 1)"),
        ({"BITS_OVERSIZE": 1}, "1"),
    ],
)
def test_bits_oversize_is_written_into_the_module(
    tmp_path, extra_params: dict[str, int], expected: str
) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    load_and_plugin(
        type="linear_array",
        id="0",
        params={
            "BITWIDTH": 8,
            "NUM_MULT": 1,
            "SIZE_INPUT": 4,
            "SIZE_OUTPUT": 2,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "WEIGHTS": "{8'sd1}",
            "BIAS": "{8'sd1}",
        }
        | extra_params,
        packages=["linear"],
        path2save=tmp_path,
    )

    code = (tmp_path / "linear_array_0.v").read_text()
    assert f"localparam integer BITS_OVERSIZE = {expected};\n" in code
    assert ".BITS_OVERSIZE(BITS_OVERSIZE)" in code


def test_weights_and_bias_are_written_into_a_lutrom(tmp_path) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    weights = "{ 8'sd8, 8'sd7, 8'sd6, 8'sd5, 8'sd4, 8'sd3, 8'sd2, 8'sd1 }"
    bias = "{ 8'sd2, 8'sd1 }"
    load_and_plugin(
        type="linear_array",
        id="0",
        params={
            "BITWIDTH": 8,
            "NUM_MULT": 2,
            "SIZE_INPUT": 4,
            "SIZE_OUTPUT": 2,
            "BITS_SCALE_BIAS": 0,
            "BITS_SCALE_DOUT": 0,
            "WEIGHTS": weights,
            "BIAS": bias,
        },
        packages=["linear"],
        path2save=tmp_path,
    )

    code = (tmp_path / "linear_array_0.v").read_text()
    rom = (tmp_path / "lutrom_dual_port_0_params.v").read_text()
    assert "LUTROM_DUAL_PORT_0_PARAMS#(" in code
    assert re.search(r"\bBIAS\s*=", code) is None
    assert "module LUTROM_DUAL_PORT_0_PARAMS" in rom
    memory = (
        "{ 8'd0, 8'sd2, 8'sd8, 8'sd7, 8'sd6, 8'sd5, "
        "8'd0, 8'sd1, 8'sd4, 8'sd3, 8'sd2, 8'sd1 }"
    )
    assert f"LUTROM_DATA = {memory};" in rom
    assert "parameter integer ROMWIDTH = 12," in rom
    assert "parameter integer NUM_PARALLEL_A = 2," in rom
    assert "parameter integer ALIGNED_A = 1," in rom
    assert "parameter integer NUM_PARALLEL_B = 1," in rom
    assert "parameter integer ALIGNED_B = 0\n" in rom


@pytest.mark.parametrize("type_name", ["linear_array", "linear_array_pipelined"])
@pytest.mark.parametrize("num_mult", [0, 3, 8])
def test_invalid_num_mult_is_rejected(tmp_path, type_name: str, num_mult: int) -> None:
    from elasticai.creator_plugins.linear.utils import load_and_plugin

    with pytest.raises(ValueError, match="divisible by NUM_MULT"):
        load_and_plugin(
            type=type_name,
            id="0",
            params={
                "BITWIDTH": 8,
                "NUM_MULT": num_mult,
                "SIZE_INPUT": 4,
                "SIZE_OUTPUT": 2,
                "BITS_SCALE_BIAS": 0,
                "BITS_SCALE_DOUT": 0,
                "WEIGHTS": "{8'sd1}",
                "BIAS": "{8'sd1}",
            },
            packages=["linear"],
            path2save=tmp_path,
        )


@pytest.mark.parametrize("num_mult", [1, 2, 4])
def test_rom_content_is_sorted_as_the_bram(num_mult: int) -> None:
    import random

    from elasticai.creator.arithmetic import int_converter
    from elasticai.creator_plugins.linear.utils import (
        build_parameter_memory,
        parameter_rom_content,
    )

    size_input, size_output, bitwidth = 8, 3, 6
    conv = int_converter(total_bits=bitwidth, signed=True)
    rng = random.Random(num_mult)
    weights = [
        [rng.randint(-32, 31) for _ in range(size_input)] for _ in range(size_output)
    ]
    bias = [rng.randint(-32, 31) for _ in range(size_output)]
    content = parameter_rom_content(
        weights=conv.integer_to_decimal_string_array_verilog(
            [value for row in weights for value in row]
        ),
        bias=conv.integer_to_decimal_string_array_verilog(bias),
        bitwidth=bitwidth,
        size_input=size_input,
        size_output=size_output,
        num_mult=num_mult,
    )

    values = [
        int(value.strip().removeprefix("-").split("d")[-1])
        * (-1 if value.strip().startswith("-") else 1)
        for value in content.strip("{} ").split(",")
    ]
    words = [value % 2**bitwidth for value in reversed(values)]
    assert words == build_parameter_memory(
        weights=weights, bias=bias, bitwidth=bitwidth, num_mult=num_mult
    )
