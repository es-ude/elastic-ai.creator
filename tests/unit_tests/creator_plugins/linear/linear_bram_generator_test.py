import pytest

from elasticai.creator_plugins.bram.utils import write_mem_file
from elasticai.creator_plugins.linear.utils import (
    build_parameter_memory,
    load_and_plugin,
)


@pytest.mark.parametrize(
    "num_mult, expected",
    [
        (1, [0xFC, 0x03, 0xFA, 0x02, 0x01, 0x05]),
        (2, [0xFC, 0x03, 0xFA, 0x00, 0x02, 0x01, 0x05, 0x00]),
    ],
)
def test_parameter_memory_ordering(num_mult: int, expected: list[int]) -> None:
    words = build_parameter_memory(
        weights=[[1, 2], [3, -4]], bias=[5, -6], bitwidth=8, num_mult=num_mult
    )
    assert words == expected


@pytest.mark.parametrize(
    "weights, bias, message",
    [
        ([[128, 0]], [0], "does not fit"),
        ([[1, 2], [3, 4]], [0], "one entry per neuron"),
    ],
)
def test_invalid_parameters_are_rejected(
    weights: list[list[int]], bias: list[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_parameter_memory(weights, bias=bias, bitwidth=8, num_mult=1)


@pytest.mark.parametrize("type_name", ["linear_bram", "linear_bram_pipelined"])
def test_more_than_two_multipliers_are_rejected(tmp_path, type_name: str) -> None:
    with pytest.raises(ValueError, match="NUM_MULT 1 or 2"):
        load_and_plugin(
            type=type_name,
            id="0",
            params={
                "BITWIDTH": 8,
                "NUM_MULT": 4,
                "SIZE_INPUT": 4,
                "SIZE_OUTPUT": 2,
                "BITS_SCALE_BIAS": 0,
                "BITS_SCALE_DOUT": 0,
            },
            packages=["linear"],
            path2save=tmp_path,
        )


def test_mem_file_uses_twos_complement(tmp_path) -> None:
    write_mem_file(path=tmp_path / "values.mem", data=[-1, -128, 127, 5], bitwidth=8)
    assert (tmp_path / "values.mem").read_text().split() == ["ff", "80", "7f", "05"]
