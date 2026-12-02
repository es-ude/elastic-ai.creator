import pytest

from elasticai.creator_plugins.softmax.utils import load_and_plugin

PARAMS = {
    "BITWIDTH_IN": 4,
    "BITWIDTH_OUT": 6,
    "NUM_INPUTS": 3,
    "NUM_ROWS": 2,
    "BITS_EXP": 4,
    "BITS_RECIP": 6,
    "RECIP_ADDR": 1,
    "SHIFT": 5,
    "Z_Y": -3,
    "LUT_EXP": [15, 7, 3],
    "LUT_RECIP": [32, 22],
}


def test_generator_writes_table_parameters_and_multiplier(tmp_path) -> None:
    load_and_plugin(
        type="softmax", id="0", params=PARAMS, packages=["softmax"], path2save=tmp_path
    )
    code = (tmp_path / "softmax_0.v").read_text()

    assert sorted(file.name for file in tmp_path.glob("*.v")) == [
        "mult_dsp_unsigned.v",
        "softmax_0.v",
    ]
    assert "module SOFTMAX_0" in code
    assert "localparam integer NUM_LUT = 3;" in code
    assert "LUT_EXP = { 4'd3, 4'd7, 4'd15 };" in code
    assert "LUT_RECIP = { 6'd22, 6'd32 };" in code
    assert "parameter integer RECIP_ADDR = 1" in code
    assert "parameter integer Z_Y = -3" in code


def test_lut_multiplier_comes_with_adders(tmp_path) -> None:
    load_and_plugin(
        type="softmax",
        id="0",
        params=PARAMS,
        packages=["softmax"],
        path2save=tmp_path,
        multiplier="mult_lut_unsigned",
    )

    assert sorted(file.name for file in tmp_path.glob("*.v")) == [
        "adder_full.v",
        "adder_half.v",
        "mult_lut_unsigned.v",
        "softmax_0.v",
    ]


@pytest.mark.parametrize(
    "name, value, match",
    [
        ("BITWIDTH_IN", 1, "BITWIDTH_IN"),
        ("BITWIDTH_OUT", 31, "BITWIDTH_OUT"),
        ("NUM_INPUTS", 0, "NUM_INPUTS"),
        ("NUM_ROWS", 0, "NUM_ROWS"),
        ("BITS_RECIP", 31, "at most"),
        ("RECIP_ADDR", 0, "RECIP_ADDR"),
        ("LUT_RECIP", [32, 64], "BITS_RECIP"),
        ("LUT_RECIP", [32, 22, 16], "2\\^RECIP_ADDR"),
        ("SHIFT", -1, "SHIFT"),
        ("Z_Y", 32, "Z_Y"),
        ("LUT_EXP", [16, 1, 1], "BITS_EXP"),
        ("LUT_EXP", [0, 1, 1], "LUT_EXP\\[0\\]"),
        ("LUT_EXP", [1] * 17, "entries"),
    ],
)
def test_generator_rejects_invalid_parameters(
    tmp_path, name: str, value: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_and_plugin(
            type="softmax",
            id="invalid",
            params=PARAMS | {name: value},
            packages=["softmax"],
            path2save=tmp_path,
        )


def test_rejects_unknown_multiplier(tmp_path) -> None:
    with pytest.raises(ValueError, match="multiplier"):
        load_and_plugin(
            type="softmax",
            id="0",
            params=PARAMS,
            packages=["softmax"],
            path2save=tmp_path,
            multiplier="mult_booth_unsigned",
        )
