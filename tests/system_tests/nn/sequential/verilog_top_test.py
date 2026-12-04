from pathlib import Path

import pytest

from elasticai.creator.nn.sequential.verilog_top import (
    create_assignments,
    create_connections,
    create_instantiations,
    create_nets,
    create_signal_definitions,
    evaluate,
    find_top_module,
    parse_modules,
    plan_layers,
)

CLOCKED = """module LAYER_{name}#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_MULT = 2,
    parameter integer SIZE_INPUT = {size_in},
    parameter integer SIZE_OUTPUT = {size_out}
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [SIZE_INPUT* BITWIDTH-1:0] DATA_IN,
    output reg signed [SIZE_OUTPUT* BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID{extra}
);
    MEMORY_{name} PARAMS (.ADR(0));
endmodule
"""

COMBINATIONAL = """module ACT_{name}#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer NUM_INPUTS = 1
)(
    input wire signed [NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output wire signed [NUM_INPUTS*BITWIDTH_OUT-1:0] Q
);
endmodule
"""


def clocked(name: str, size_in: int, size_out: int, extra: str = ""):
    [module] = parse_modules(
        CLOCKED.format(name=name, size_in=size_in, size_out=size_out, extra=extra)
    )
    return module


def combinational(name: str):
    [module] = parse_modules(COMBINATIONAL.format(name=name))
    return module


def test_expressions_with_verilog_literals_are_evaluated() -> None:
    assert evaluate("SIZE*BITWIDTH-'d1", {"SIZE": 3, "BITWIDTH": 8}) == 23
    assert (
        evaluate("(LENGTH-KERNEL)/STRIDE+1", {"LENGTH": 7, "KERNEL": 2, "STRIDE": 2})
        == 3
    )
    assert evaluate("$clog2(N)", {"N": 5}) == 3


def test_ports_and_parameters_are_parsed() -> None:
    module = clocked("A", 4, 2)
    assert module.name == "LAYER_A"
    assert module.parameters == {
        "BITWIDTH": 8,
        "NUM_MULT": 2,
        "SIZE_INPUT": 4,
        "SIZE_OUTPUT": 2,
    }
    assert module.is_clocked
    assert not module.is_combinational
    assert module.width("DATA_IN") == 32
    assert module.width("DATA_OUT") == 16
    assert module.width("EN") == 1


def test_top_module_of_a_folder_is_the_one_not_instantiated(tmp_path: Path) -> None:
    (tmp_path / "layer.v").write_text(
        CLOCKED.format(name="A", size_in=1, size_out=1, extra="")
    )
    (tmp_path / "memory.v").write_text("module MEMORY_A(input wire ADR);\nendmodule\n")
    assert find_top_module(tmp_path).name == "LAYER_A"


def test_clocked_layers_are_chained_and_combinational_ones_are_wired() -> None:
    layers = plan_layers(
        [
            ("i_first", clocked("A", 4, 3)),
            ("i_act", combinational("B")),
            ("i_second", clocked("C", 3, 2, ",\n    input wire PARAM_WE")),
        ],
        width_in=32,
    )
    assert layers[-1].width("DATA_OUT") == 16
    assert layers[1].overrides == {"NUM_INPUTS": 3}
    assert create_connections(layers) == {
        "i_first_CLK_SYS": "CLK_SYS",
        "i_first_RSTN": "RSTN",
        "i_first_EN": "EN",
        "i_first_DO_CALC": "DO_CALC",
        "i_first_DATA_IN": "DATA_IN",
        "i_first_NEXT_RDY": "i_second_MOD_RDY",
        "i_act_A": "i_first_DATA_OUT",
        "i_second_CLK_SYS": "CLK_SYS",
        "i_second_RSTN": "RSTN",
        "i_second_EN": "EN",
        "i_second_DO_CALC": "i_first_DATA_VALID",
        "i_second_DATA_IN": "i_act_Q",
        "i_second_PARAM_WE": "'d0",
        "i_second_NEXT_RDY": "NEXT_RDY",
        "DATA_OUT": "i_second_DATA_OUT",
        "DATA_VALID": "i_second_DATA_VALID",
        "MOD_RDY": "i_first_MOD_RDY",
    }


def test_connected_ports_share_one_net() -> None:
    layers = plan_layers(
        [
            ("i_first", clocked("A", 4, 3)),
            ("i_act", combinational("B")),
            ("i_second", clocked("C", 3, 2)),
        ],
        32,
    )
    nets = create_nets(layers)
    assert nets["i_first_DATA_OUT"] == nets["i_act_A"] == "i_first_DATA_OUT"
    assert nets["i_act_Q"] == nets["i_second_DATA_IN"] == "i_act_Q"
    assert nets["i_second_MOD_RDY"] == nets["i_first_NEXT_RDY"] == "i_second_MOD_RDY"
    assert nets["i_first_DATA_IN"] == "DATA_IN"
    assert nets["i_second_NEXT_RDY"] == "NEXT_RDY"
    assert nets["i_second_DATA_OUT"] == "DATA_OUT"
    assert nets["i_first_MOD_RDY"] == "MOD_RDY"
    assert create_assignments(layers) == []


def test_only_nets_between_the_layers_get_a_wire() -> None:
    layers = plan_layers(
        [("i_first", clocked("A", 4, 3)), ("i_act", combinational("B"))], 32
    )
    assert create_signal_definitions(layers) == ["wire [23:0] i_first_DATA_OUT;"]


def test_parameters_and_ports_are_written_in_own_lines() -> None:
    layers = plan_layers(
        [("i_first", clocked("A", 4, 3)), ("i_act", combinational("B"))], 32
    )
    assert create_instantiations(layers) == [
        "LAYER_A #(",
        "    .NUM_MULT(2)",
        ") i_first (",
        "    .CLK_SYS(CLK_SYS),",
        "    .RSTN(RSTN),",
        "    .EN(EN),",
        "    .DO_CALC(DO_CALC),",
        "    .MOD_RDY(MOD_RDY),",
        "    .NEXT_RDY(NEXT_RDY),",
        "    .DATA_IN(DATA_IN),",
        "    .DATA_OUT(i_first_DATA_OUT),",
        "    .DATA_VALID(DATA_VALID)",
        ");",
        "ACT_B #(",
        "    .NUM_INPUTS(3)",
        ") i_act (",
        "    .A(i_first_DATA_OUT),",
        "    .Q(DATA_OUT)",
        ");",
    ]


def test_several_parameters_are_separated_by_commas() -> None:
    [module] = parse_modules(
        COMBINATIONAL.replace(
            "parameter integer NUM_INPUTS = 1",
            "parameter integer NUM_INPUTS = 1,\n    parameter integer NUM_MULT = 4",
        ).format(name="C")
    )
    layers = plan_layers([("i_act", module)], 24)
    assert create_instantiations(layers)[:4] == [
        "ACT_C #(",
        "    .NUM_MULT(4),",
        "    .NUM_INPUTS(3)",
        ") i_act (",
    ]


def test_network_without_clocked_layer_passes_the_handshake() -> None:
    layers = plan_layers([("i_act", combinational("A"))], 8)
    connections = create_connections(layers)
    assert connections["DATA_VALID"] == "DO_CALC"
    assert connections["MOD_RDY"] == "NEXT_RDY"
    assert connections["DATA_OUT"] == "i_act_Q"
    assert create_assignments(layers) == [
        "assign DATA_VALID = DO_CALC;",
        "assign MOD_RDY = NEXT_RDY;",
    ]


def test_different_sizes_of_neighbouring_layers_are_rejected() -> None:
    modules = [("i_first", clocked("A", 4, 3)), ("i_second", clocked("B", 4, 2))]
    with pytest.raises(ValueError, match="i_second: DATA_IN has 32 bits"):
        plan_layers(modules, width_in=32)
