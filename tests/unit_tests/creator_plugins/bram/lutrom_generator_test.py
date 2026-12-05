from pathlib import Path
from typing import Any

import pytest

from elasticai.creator_plugins.bram.utils import load_and_plugin

SINGLE: dict[str, Any] = {
    "BITWIDTH": 6,
    "ROMWIDTH": 5,
    "LUTROM_DATA": "{ 6'd4, 6'd3, 6'd2, 6'd1, 6'd0 }",
}
DUAL: dict[str, Any] = SINGLE | {"NUM_PARALLEL_A": 2, "NUM_PARALLEL_B": 3}


def generate(type: str, params: dict[str, Any], path: Path) -> str:
    load_and_plugin(type=type, id="0", params=params, packages=["bram"], path2save=path)
    return (path / f"{type}_0.v").read_text()


TYPES = [("lutrom_single_port", SINGLE), ("lutrom_dual_port", DUAL)]


@pytest.mark.parametrize("type, params", TYPES)
def test_chunk_words_default_is_4096(tmp_path: Path, type: str, params: dict) -> None:
    code = generate(type, params, tmp_path)

    assert "parameter integer CHUNK_WORDS = 4096" in code


@pytest.mark.parametrize("type, params", TYPES)
def test_chunk_words_is_set_from_the_attributes(
    tmp_path: Path, type: str, params: dict
) -> None:
    code = generate(type, params | {"CHUNK_WORDS": 8}, tmp_path)

    assert "parameter integer CHUNK_WORDS = 8" in code


def test_single_port_keeps_the_other_parameters_and_the_content(
    tmp_path: Path,
) -> None:
    params = SINGLE | {"NUM_PARALLEL": 2, "ALIGNED": 1}
    code = generate("lutrom_single_port", params, tmp_path)

    assert "module LUTROM_SINGLE_PORT_0" in code
    assert "parameter integer ROMWIDTH = 5" in code
    assert "parameter integer NUM_PARALLEL = 2" in code
    assert "parameter integer ALIGNED = 1" in code
    assert "{ 6'd4, 6'd3, 6'd2, 6'd1, 6'd0 }" in code
