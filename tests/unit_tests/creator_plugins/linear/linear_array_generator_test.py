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
