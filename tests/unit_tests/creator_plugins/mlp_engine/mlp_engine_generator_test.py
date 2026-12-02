from typing import Any

import pytest

from elasticai.creator_plugins.mlp_engine.src.mlp_engine import (
    computation_cycles,
    hardware_forward,
    layer_offsets,
    num_params,
    tanh_steps,
)
from elasticai.creator_plugins.mlp_engine.utils import load_and_plugin

VHDL_TANH_STEPS = [
    tuple(map(int, step.split(":")))
    for step in (
        "-128:-31 -66:-30 -54:-29 -48:-28 -43:-27 -39:-26 -36:-25 -33:-24 "
        "-31:-23 -28:-22 -26:-21 -25:-20 -23:-19 -21:-18 -20:-17 -18:-16 "
        "-17:-15 -16:-14 -15:-13 -13:-12 -12:-11 -11:-10 -10:-9 -9:-8 -8:-7 "
        "-7:-6 -6:-5 -5:-4 -4:-3 -3:-2 -2:-1 -1:0 2:1 3:2 4:3 5:4 6:5 7:6 8:7 "
        "9:8 10:9 11:10 12:11 13:12 14:13 16:14 17:15 18:16 19:17 21:18 22:19 "
        "24:20 26:21 27:22 29:23 32:24 34:25 37:26 40:27 44:28 49:29 55:30 "
        "67:31"
    ).split()
]

PARAMS: dict[str, Any] = {
    "BITWIDTH": 8,
    "FRAC_WIDTH": 5,
    "ACC_WIDTH": 16,
    "NUM_MULT": 4,
    "LAYER_DIMS": [3, 2, 1],
    "PARAMS": [1, -1, 2, 3, 4, 5, 6, 7, 0, 8, 9],
    "LAYER_ACT": [True, False],
    "ACT": tanh_steps(8, 5),
}


def tanh(value: int, steps: tuple[list[int], list[int]]) -> int:
    for threshold, result in zip(*steps):
        if value <= threshold:
            return result
    return steps[1][-1]


def test_tanh_is_the_function_of_the_vhdl_design() -> None:
    steps = tanh_steps(8, 5)
    table = [tanh(x, steps) for x in range(-128, 128)]
    starts = [(x, table[x + 128]) for x in range(-128, 128)]
    starts = [s for i, s in enumerate(starts) if i == 0 or s[1] != table[i - 1]]

    assert starts == VHDL_TANH_STEPS


def test_memory_layout_of_the_autoencoder() -> None:
    assert num_params([32, 20, 14, 3]) == 999
    assert layer_offsets([32, 20, 14, 3]) == [0, 660, 954]
    assert computation_cycles([32, 20, 14, 3], 4) == 1 + 20 * 10 + 14 * 7 + 3 * 6


def test_accumulator_wraps_around_and_sign_change_saturates() -> None:
    params = PARAMS | {
        "LAYER_DIMS": [3, 1],
        "LAYER_ACT": [False],
        "PARAMS": [0, 127, 127, 127],
        "ACC_WIDTH": 16,
    }

    assert hardware_forward(params, [127, 127, 127]) == [-23]
    assert hardware_forward(params | {"ACC_WIDTH": 24}, [127, 127, 127]) == [127]


def test_activation_only_where_layer_act_is_set() -> None:
    params = PARAMS | {"LAYER_DIMS": [1, 1], "PARAMS": [0, 32]}

    assert hardware_forward(params | {"LAYER_ACT": [False]}, [64]) == [64]
    assert hardware_forward(params | {"LAYER_ACT": [True]}, [64]) == [30]


def test_result_is_rounded_towards_zero() -> None:
    params = PARAMS | {"LAYER_DIMS": [1, 1], "LAYER_ACT": [False], "PARAMS": [0, 1]}

    assert hardware_forward(params, [-33]) == [-1]
    assert hardware_forward(params, [33]) == [1]


def test_generator_writes_network_activation_memory_and_multiplier(tmp_path) -> None:
    load_and_plugin(
        type="mlp_engine_array",
        id="0",
        params=PARAMS,
        packages=["mlp_engine"],
        path2save=tmp_path,
    )
    code = (tmp_path / "mlp_engine_array_0.v").read_text()

    assert sorted(file.name for file in tmp_path.glob("*.v")) == [
        "lutrom_single_port_0_param.v",
        "mlp_engine_array_0.v",
        "mult_dsp_signed.v",
        "precomputed_scalar_0_act.v",
    ]
    assert "module MLP_ENGINE_ARRAY_0" in code
    assert "PRECOMPUTED_SCALAR_0_ACT#(" in code
    assert "LUTROM_SINGLE_PORT_0_PARAM#(" in code
    assert (
        "localparam [(NUM_LAYERS+1)*BITS_DIM-1:0] LAYER_DIMS = { 3'd1, 3'd2, 3'd3 };"
        in code
    )
    assert (
        "localparam [NUM_LAYERS*BITS_ADR-1:0] LAYER_OFFSETS = { 4'd8, 4'd0 };" in code
    )
    assert "localparam [NUM_LAYERS-1:0] LAYER_ACT = { 1'd0, 1'd1 };" in code
    assert "parameter integer NUM_LAYERS = 2" in code
    assert "parameter integer MAX_DIM = 3" in code
    assert "parameter integer MAX_HIDDEN = 2" in code


@pytest.mark.parametrize(
    "name, value, match",
    [
        ("BITWIDTH", 1, "BITWIDTH"),
        ("FRAC_WIDTH", 8, "FRAC_WIDTH"),
        ("ACC_WIDTH", 12, "ACC_WIDTH"),
        ("NUM_MULT", 0, "NUM_MULT"),
        ("LAYER_DIMS", [3], "LAYER_DIMS"),
        ("LAYER_ACT", [True], "LAYER_ACT"),
        ("PARAMS", [1, 2], "PARAMS needs"),
        ("PARAMS", [1, -1, 2, 3, 4, 5, 6, 7, 0, 8, 128], "fit into BITWIDTH"),
    ],
)
def test_generator_rejects_invalid_parameters(
    tmp_path, name: str, value: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_and_plugin(
            type="mlp_engine_array",
            id="invalid",
            params=PARAMS | {name: value},
            packages=["mlp_engine"],
            path2save=tmp_path,
        )


def test_bram_generator_writes_memory_file_and_bram(tmp_path) -> None:
    params = PARAMS | {"NUM_MULT": 2}
    load_and_plugin(
        type="mlp_engine_bram",
        id="0",
        params=params,
        packages=["mlp_engine"],
        path2save=tmp_path,
    )
    code = (tmp_path / "mlp_engine_bram_0.v").read_text()
    words = (tmp_path / "mlp_engine_bram_0_params.mem").read_text().split()

    assert sorted(file.name for file in tmp_path.glob("*.v")) == [
        "bram_dual.v",
        "mlp_engine_bram_0.v",
        "mult_dsp_signed.v",
        "precomputed_scalar_0_act.v",
    ]
    assert "module MLP_ENGINE_BRAM_0" in code
    assert "PRECOMPUTED_SCALAR_0_ACT#(" in code
    assert "BRAM_DUAL#(" in code
    assert 'parameter BRAM_PATH = "mlp_engine_bram_0_params.mem"' in code
    assert f"parameter integer NUM_PARAMS = {len(PARAMS['PARAMS'])}," in code
    assert [int(word, 16) for word in words] == [v % 256 for v in PARAMS["PARAMS"]]


def test_bram_generator_rejects_more_than_two_multipliers(tmp_path) -> None:
    with pytest.raises(ValueError, match="NUM_MULT 1 or 2"):
        load_and_plugin(
            type="mlp_engine_bram",
            id="0",
            params=PARAMS | {"NUM_MULT": 3},
            packages=["mlp_engine"],
            path2save=tmp_path,
        )
