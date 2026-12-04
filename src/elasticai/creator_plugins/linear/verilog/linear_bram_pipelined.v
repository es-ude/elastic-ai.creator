//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     29.11.2026, 12:00:00
// Last Change:     04.12.2026, 13:02:05
// Copied on: 	    §{date_copy_created}
// Module Name:     Template of a BRAM-used linear / fully connected layer (only inference, pipelined)
// Target Devices:  FPGA
// Tool Versions:   1v1
// Processing:      Same behaviour as LINEAR_ARRAY_PIPELINED: DATA_OUT is an own register which keeps
//                  the last complete result. DATA_VALID is low while EN is low and after an aborted run.
//                  After reset, DATA_VALID stays low until the first complete run.
//                  A run takes one cycle per neuron more than LINEAR_ARRAY_PIPELINED.
//                  Weights and bias are changed through the PARAM_* ports while the layer inside is idle
//                  and no run is starting, see linear_bram.
//                  NEXT_RDY is the MOD_RDY of the following layer. A finished result is kept inside until
//                  NEXT_RDY is high, then it is taken into DATA_OUT and DATA_VALID rises. Meanwhile this layer
//                  can compute the next input, so the layers work independent of each other.
//                  DO_CALC must not depend combinationally on MOD_RDY.
// Dependencies:    linear_bram, MAC (BRAM) operator, BRAM_DUAL, multipliers (DSP, LUT)
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  SIZE_INPUT      --> Number of input values (divisible by NUM_MULT)
//                  SIZE_OUTPUT     --> Number of output values (=number of neurons)
//                  NUM_MULT        --> Number of multiplier units used in the MAC (1 or 2)
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//////////////////////////////////////////////////////////////////////////////////


module LINEAR_BRAM_PIPELINED#(
    parameter integer BITWIDTH = 8,
    parameter integer SIZE_INPUT = 4,
    parameter integer SIZE_OUTPUT = 3,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [SIZE_INPUT* BITWIDTH-1:0] DATA_IN,
    output reg signed [SIZE_OUTPUT* BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [$clog2(SIZE_OUTPUT * (SIZE_INPUT + NUM_MULT))-1:0] PARAM_ADR,
    input wire [BITWIDTH-1:0] PARAM_DIN
);

    wire [SIZE_OUTPUT* BITWIDTH-1:0] linear_dout;
    wire linear_done, done_rise, has_result, transfer;
    reg linear_done_dly, result_pending, out_valid;

    assign done_rise = linear_done && !linear_done_dly;
    assign has_result = done_rise || result_pending;
    assign transfer = EN && has_result && NEXT_RDY;
    assign DATA_VALID = EN && out_valid && linear_done;

    LINEAR_BRAM#(
        .BITWIDTH(BITWIDTH),
        .SIZE_INPUT(SIZE_INPUT),
        .SIZE_OUTPUT(SIZE_OUTPUT),
        .NUM_MULT(NUM_MULT),
        .BITS_SCALE_BIAS(BITS_SCALE_BIAS),
        .BITS_SCALE_DOUT(BITS_SCALE_DOUT)
    ) LINEAR (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(DO_CALC),
        .MOD_RDY(MOD_RDY),
        .NEXT_RDY(!has_result),
        .DATA_IN(DATA_IN),
        .DATA_OUT(linear_dout),
        .DATA_VALID(linear_done),
        .PARAM_WE(PARAM_WE),
        .PARAM_ADR(PARAM_ADR),
        .PARAM_DIN(PARAM_DIN)
    );

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            linear_done_dly <= 1'd1;
            result_pending <= 1'd0;
            out_valid <= 1'd0;
            DATA_OUT <= 'd0;
        end else begin
            linear_done_dly <= (EN) ? linear_done : linear_done_dly;
            result_pending <= has_result && !transfer;
            out_valid <= (EN) ? (transfer || (out_valid && linear_done)) : out_valid;
            DATA_OUT <= (transfer) ? linear_dout : DATA_OUT;
        end
    end

endmodule
