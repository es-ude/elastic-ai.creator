module $layer_name#(
    parameter integer BITWIDTH_IN = $bitwidth_in,
    parameter integer BITWIDTH_OUT = $bitwidth_out,
    parameter integer SIZE_INPUT = $size_input,
    parameter integer SIZE_OUTPUT = $size_output
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [SIZE_INPUT* BITWIDTH_IN-1:0] DATA_IN,
    output wire signed [SIZE_OUTPUT* BITWIDTH_OUT-1:0] DATA_OUT,
    output wire DATA_VALID
);
    // The layers are not connected yet
endmodule
