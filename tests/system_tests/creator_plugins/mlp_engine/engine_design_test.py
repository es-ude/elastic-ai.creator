from pathlib import Path

import pytest

from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Conv1d, Linear, ReLU
from elasticai.creator.nn.sequential.design import Sequential as SequentialDesign
from elasticai.creator.nn.sequential.verilog_top import find_top_module
from elasticai.creator_plugins.mlp_engine.design import MlpEngineDesign


def create_model() -> Sequential:
    return Sequential(
        Linear(in_features=6, out_features=4, total_bits=8, frac_bits=5),
        ReLU(total_bits=8),
        Linear(in_features=4, out_features=2, total_bits=8, frac_bits=5),
    )


def file_names(folder: Path) -> list[str]:
    return sorted(file.name for file in folder.glob("*.v"))


def test_create_design_keeps_one_module_per_layer() -> None:
    assert isinstance(create_model().create_design("net"), SequentialDesign)


def test_create_engine_returns_the_engine_with_the_sizes_of_the_network() -> None:
    engine = create_model().create_engine("net")
    assert isinstance(engine, MlpEngineDesign)
    assert engine.name == "net"
    assert engine.in_feature_num == 6
    assert engine.out_feature_num == 2


def test_engine_with_parameters_in_a_rom_is_written_to_one_folder(
    tmp_path: Path,
) -> None:
    create_model().create_engine("net", num_mult=4).save_to(tmp_path, take_vhdl=False)
    assert file_names(tmp_path) == [
        "lutrom_single_port_net_bias.v",
        "lutrom_single_port_net_weights.v",
        "mac_core.v",
        "mlp_engine_array_net.v",
        "mult_dsp_signed.v",
        "precomputed_scalar_net_act.v",
    ]


def test_engine_has_the_interface_of_a_layer(tmp_path: Path) -> None:
    create_model().create_engine("net").save_to(tmp_path, take_vhdl=False)
    top = find_top_module(tmp_path)
    assert top.name == "MLP_ENGINE_ARRAY_NET"
    assert top.is_clocked
    assert {"CLK_SYS", "RSTN", "EN", "DO_CALC", "MOD_RDY", "NEXT_RDY"} <= set(top.ports)
    assert top.reads_by_address
    assert "VEC_IN" not in top.ports
    assert top.width("DATA_IN", {"NUM_MULT": 2}) == 2 * 8
    assert top.width("ADR_IN", {"NUM_MULT": 2}) == 2 * 3
    assert top.provides_read_port
    assert top.width("DATA_OUT", {"NUM_READ_OUT": 2}) == 2 * 8
    assert top.width("ADR_OUT", {"NUM_READ_OUT": 2}) == 2 * 2


def test_engine_with_bram_shares_multiplier_and_memory_module(tmp_path: Path) -> None:
    engine = create_model().create_engine(
        "net", use_bram=True, use_lut_mult=True, num_mult=2
    )
    shared = tmp_path / "shared"
    engine.save_to(tmp_path / "net", take_vhdl=False, shared_destination=shared)
    assert file_names(tmp_path / "net") == [
        "mlp_engine_bram_net.v",
        "precomputed_scalar_net_act.v",
    ]
    assert (tmp_path / "net" / "mlp_engine_bram_net_params.mem").is_file()
    assert file_names(shared) == [
        "adder_full.v",
        "adder_half.v",
        "bram_dual.v",
        "mac_core.v",
        "mult_lut_signed.v",
    ]


def test_unknown_engine_is_rejected() -> None:
    with pytest.raises(ValueError, match="engine has to be one of"):
        create_model().create_engine("net", engine="systolic")


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(TypeError, match="memory"):
        create_model().create_engine("net", memory="bram")


def test_network_which_is_not_a_chain_of_linear_layers_is_rejected() -> None:
    model = Sequential(
        Conv1d(
            in_channels=1,
            out_channels=2,
            kernel_size=3,
            total_bits=8,
            frac_bits=5,
        )
    )
    with pytest.raises(ValueError, match="has to start with a Linear"):
        model.create_engine("net")


def test_engine_exists_only_in_verilog(tmp_path: Path) -> None:
    engine = create_model().create_engine("net")
    with pytest.raises(NotImplementedError, match="only in Verilog"):
        engine.save_to(tmp_path)
    with pytest.raises(TypeError, match="pathlib.Path"):
        engine.save_to("net", take_vhdl=False)  # type: ignore[arg-type]
