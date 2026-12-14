from pathlib import Path

import pytest

from elasticai.creator.nn.sequential.verilog_top import (
    create_assignments,
    create_connections,
    create_instantiations,
    create_multiplier_parameters,
    create_nets,
    create_signal_definitions,
    evaluate,
    find_top_module,
    input_ports,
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
    input wire signed [SIZE_INPUT* BITWIDTH-1:0] VEC_IN,
    output reg signed [SIZE_OUTPUT* BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID{extra}
);
    MEMORY_{name} PARAMS (.ADR(0));
endmodule
"""

ADDRESSED = """module LAYER_{name}#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_MULT = {num_mult},
    parameter integer SIZE_INPUT = {size_in},
    parameter integer SIZE_OUTPUT = {size_out},
    parameter integer NUM_RD = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [NUM_MULT*$clog2(SIZE_INPUT + 1)-1:0] ADR_IN,
    input wire signed [NUM_MULT*BITWIDTH-1:0] DATA_IN,
    input wire [NUM_RD*$clog2(SIZE_OUTPUT + 1)-1:0] ADR_OUT,
    output wire signed [NUM_RD*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID
);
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


def output_multiplexer(vector: str) -> list[str]:
    return [
        "genvar g_data_out;",
        "generate",
        "    for (g_data_out = 0; g_data_out < NUM_READ_OUT; g_data_out = g_data_out + 1) begin : g_data_out_rd",
        "        assign DATA_OUT[g_data_out * BITWIDTH_OUT +: BITWIDTH_OUT] = "
        f"{vector}[ADR_OUT[g_data_out * $clog2(SIZE_OUTPUT + 1) +: $clog2(SIZE_OUTPUT + 1)] "
        "* BITWIDTH_OUT +: BITWIDTH_OUT];",
        "    end",
        "endgenerate",
    ]


def clocked(name: str, size_in: int, size_out: int, extra: str = ""):
    [module] = parse_modules(
        CLOCKED.format(name=name, size_in=size_in, size_out=size_out, extra=extra)
    )
    return module


def addressed(name: str, num_mult: int, size_in: int, size_out: int):
    [module] = parse_modules(
        ADDRESSED.format(
            name=name, num_mult=num_mult, size_in=size_in, size_out=size_out
        )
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
    assert module.width("VEC_IN") == 32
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
        "i_first_VEC_IN": "VEC_IN",
        "i_first_NEXT_RDY": "i_second_MOD_RDY",
        "i_act_A": "i_first_DATA_OUT",
        "i_second_CLK_SYS": "CLK_SYS",
        "i_second_RSTN": "RSTN",
        "i_second_EN": "EN",
        "i_second_DO_CALC": "i_first_DATA_VALID",
        "i_second_VEC_IN": "i_act_Q",
        "i_second_PARAM_WE": "'d0",
        "i_second_NEXT_RDY": "NEXT_RDY",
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
    assert nets["i_act_Q"] == nets["i_second_VEC_IN"] == "i_act_Q"
    assert nets["i_second_MOD_RDY"] == nets["i_first_NEXT_RDY"] == "i_second_MOD_RDY"
    assert nets["i_first_VEC_IN"] == "VEC_IN"
    assert nets["i_second_NEXT_RDY"] == "NEXT_RDY"
    assert nets["i_second_DATA_OUT"] == "i_second_DATA_OUT"
    assert nets["i_first_MOD_RDY"] == "MOD_RDY"
    assert create_assignments(layers) == output_multiplexer("i_second_DATA_OUT")


def test_only_nets_between_the_layers_get_a_wire() -> None:
    layers = plan_layers(
        [("i_first", clocked("A", 4, 3)), ("i_act", combinational("B"))], 32
    )
    assert create_signal_definitions(layers) == [
        "wire [23:0] i_act_Q;",
        "wire [23:0] i_first_DATA_OUT;",
    ]


def test_parameters_and_ports_are_written_in_own_lines() -> None:
    layers = plan_layers(
        [("i_first", clocked("A", 4, 3)), ("i_act", combinational("B"))], 32
    )
    assert create_instantiations(layers) == [
        "LAYER_A #(",
        "    .NUM_MULT(NUM_MULT_I_FIRST)",
        ") i_first (",
        "    .CLK_SYS(CLK_SYS),",
        "    .RSTN(RSTN),",
        "    .EN(EN),",
        "    .DO_CALC(DO_CALC),",
        "    .MOD_RDY(MOD_RDY),",
        "    .NEXT_RDY(NEXT_RDY),",
        "    .VEC_IN(VEC_IN),",
        "    .DATA_OUT(i_first_DATA_OUT),",
        "    .DATA_VALID(DATA_VALID)",
        ");",
        "ACT_B #(",
        "    .NUM_INPUTS(3)",
        ") i_act (",
        "    .A(i_first_DATA_OUT),",
        "    .Q(i_act_Q)",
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
    assert "DATA_OUT" not in connections
    assert create_assignments(layers) == [
        "assign DATA_VALID = DO_CALC;",
        "assign MOD_RDY = NEXT_RDY;",
        *output_multiplexer("i_act_Q"),
    ]


def test_different_sizes_of_neighbouring_layers_are_rejected() -> None:
    modules = [("i_first", clocked("A", 4, 3)), ("i_second", clocked("B", 4, 2))]
    with pytest.raises(ValueError, match="i_second: VEC_IN has 32 bits"):
        plan_layers(modules, width_in=32)


def addressed_network():
    return plan_layers(
        [
            ("i_first", addressed("A", 2, 4, 3)),
            ("i_act", combinational("B")),
            ("i_second", addressed("C", 1, 3, 2)),
        ],
        width_in=32,
    )


def test_layers_which_read_by_address_are_connected_to_the_read_port() -> None:
    layers = addressed_network()
    assert [layer.direct for layer in layers] == [False, False, True]
    assert layers[0].overrides == {"NUM_RD": 1}
    assert layers[1].overrides == {"NUM_INPUTS": 1}
    assert layers[1].lane_wise
    assert layers[0].parameters["NUM_RD"] == "NUM_MULT_I_SECOND"
    assert layers[1].parameters["NUM_INPUTS"] == "NUM_MULT_I_SECOND"
    connections = create_connections(layers)
    assert connections["i_first_ADR_OUT"] == "i_second_ADR_IN"
    assert connections["i_act_A"] == "i_first_DATA_OUT"
    assert connections["i_second_DATA_IN"] == "i_act_Q"


def test_the_output_of_the_network_is_the_read_port_of_the_last_layer() -> None:
    layers = addressed_network()
    assert layers[2].output_direct
    assert not layers[2].serves_vector
    assert layers[2].overrides == {"NUM_RD": 1}
    assert layers[2].parameters["NUM_RD"] == "NUM_READ_OUT"
    connections = create_connections(layers)
    assert connections["i_second_ADR_OUT"] == "ADR_OUT"
    assert connections["DATA_OUT"] == "i_second_DATA_OUT"
    assert "wire [3:0] i_second_ADR_OUT;" not in create_signal_definitions(layers)
    assert not any("genvar" in line for line in create_assignments(layers))


def test_activation_functions_behind_the_last_layer_work_on_the_read_words() -> None:
    layers = plan_layers(
        [("i_first", addressed("A", 2, 4, 3)), ("i_act", combinational("B"))],
        32,
        num_read=2,
    )
    assert layers[1].output_direct
    assert layers[0].overrides == {"NUM_RD": 2}
    assert layers[1].overrides == {"NUM_INPUTS": 2}
    assert layers[1].parameters["NUM_INPUTS"] == "NUM_READ_OUT"
    connections = create_connections(layers)
    assert connections["i_first_ADR_OUT"] == "ADR_OUT"
    assert connections["i_act_A"] == "i_first_DATA_OUT"
    assert connections["DATA_OUT"] == "i_act_Q"


def test_the_network_input_is_the_read_port_of_the_first_layer() -> None:
    layers = addressed_network()
    assert layers[0].address_input
    assert not layers[1].address_input
    assert layers[0].parameters["NUM_MULT"] == "NUM_READ_IN"
    assert layers[2].parameters["NUM_MULT"] == "NUM_MULT_I_SECOND"
    assert create_multiplier_parameters(layers) == [
        "localparam integer NUM_MULT_I_SECOND = 1;"
    ]
    connections = create_connections(layers)
    assert connections["ADR_IN"] == "i_first_ADR_IN"
    assert connections["i_first_DATA_IN"] == "DATA_IN"
    nets = create_nets(layers)
    assert nets["i_first_ADR_IN"] == "ADR_IN"
    assert nets["i_first_DATA_IN"] == "DATA_IN"
    definitions = create_signal_definitions(layers)
    assert "wire [15:0] i_first_DATA_IN;" not in definitions
    assert "wire [5:0] i_first_ADR_IN;" not in definitions
    assert not any("DATA_IN" in line for line in create_assignments(layers))
    parameter, ports = input_ports(layers)
    assert parameter == ",\n    parameter integer NUM_READ_IN = 2"
    assert "output wire [NUM_READ_IN*$clog2(SIZE_INPUT + 1)-1:0] ADR_IN" in ports
    assert "input wire signed [NUM_READ_IN* BITWIDTH_IN-1:0] DATA_IN" in ports


def test_the_network_input_is_a_vector_if_the_first_layer_does_not_read_by_address() -> (
    None
):
    layers = plan_layers([("i_first", clocked("A", 4, 3))], 32)
    assert not layers[0].address_input
    assert input_ports(layers) == (
        "",
        "input wire signed [SIZE_INPUT* BITWIDTH_IN-1:0] VEC_IN,",
    )


def test_a_layer_without_address_port_behind_the_producer_gets_the_vector() -> None:
    layers = plan_layers(
        [
            ("i_first", addressed("A", 2, 4, 3)),
            ("i_act", combinational("B")),
            ("i_vector", clocked("C", 3, 3)),
        ],
        32,
    )
    assert layers[0].serves_vector
    assert layers[0].overrides == {"NUM_RD": 3}
    assert layers[1].overrides == {"NUM_INPUTS": 3}
    assert not layers[2].output_direct
    connections = create_connections(layers)
    assert connections["i_act_A"] == "i_first_DATA_OUT"
    assert connections["i_first_ADR_OUT"] == "i_first_ADR_OUT"
    assert "DATA_OUT" not in connections
    assignments = create_assignments(layers)
    assert output_multiplexer("i_vector_DATA_OUT")[-3] in assignments
