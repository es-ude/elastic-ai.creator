//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     29.11.2026, 12:00:00
// Last Change:     12.12.2026, 17:20:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Template of a BRAM-used linear / fully connected layer (only inference, pipelined)
// Target Devices:  FPGA
// Tool Versions:   1v2
// Processing:      Same as LINEAR_ARRAY_PIPELINED, weights and bias in a BRAM (PARAM_* ports, see linear_bram).
// Dependencies:    linear_bram, MAC core, BRAM_DUAL, multipliers (DSP, LUT)
//
// State: 	        Not tested!
// Improvements:    None
// Data ports:      ADR_IN          --> (out) NUM_MULT addresses of the input values (one per multiplier, value
//                                      cnt_group * NUM_MULT + k), each $clog2(SIZE_INPUT + 1) bits wide
//                  DATA_IN         --> (in) NUM_MULT input values, the value of ADR_IN[k] in bits [k*BITWIDTH +: BITWIDTH],
//                                      combinational read, valid in the cycle of the address
//                  ADR_OUT         --> (in) NUM_RD addresses of results, each $clog2(SIZE_OUTPUT + 1) bits
//                  DATA_OUT        --> (out) NUM_RD results of the addresses, combinational read from the result register,
//                                      valid with DATA_VALID. With NUM_RD = SIZE_OUTPUT and ADR_OUT[k] = k it is the vector
//                                      of all results, neuron j is DATA_OUT[j * BITWIDTH +: BITWIDTH]
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  SIZE_INPUT      --> Number of input values (divisible by NUM_MULT)
//                  SIZE_OUTPUT     --> Number of output values (=number of neurons)
//                  NUM_MULT        --> Number of multiplier units used in the MAC
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//                  NUM_RD          --> Number of results which are read per cycle with ADR_OUT (= NUM_MULT of the layer behind, or the number of all results to get them as one vector)
//////////////////////////////////////////////////////////////////////////////////


module LINEAR_BRAM_PIPELINED#(
    parameter integer BITWIDTH = 8,
    parameter integer SIZE_INPUT = 4,
    parameter integer SIZE_OUTPUT = 3,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0,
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
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [$clog2(SIZE_OUTPUT * SIZE_INPUT / NUM_MULT + 1 + SIZE_OUTPUT)-1:0] PARAM_ADR,
    input wire [NUM_MULT*BITWIDTH-1:0] PARAM_DIN
);

    localparam integer BITS_RD_PORT = $clog2(SIZE_OUTPUT + 1);

    wire [SIZE_OUTPUT* BITWIDTH-1:0] linear_dout;
    wire [SIZE_OUTPUT*BITS_RD_PORT-1:0] linear_adr;
    reg signed [SIZE_OUTPUT* BITWIDTH-1:0] result_out;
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
        .BITS_SCALE_DOUT(BITS_SCALE_DOUT),
        .NUM_RD(SIZE_OUTPUT)
    ) LINEAR (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(DO_CALC),
        .MOD_RDY(MOD_RDY),
        .NEXT_RDY(!has_result),
        .ADR_IN(ADR_IN),
        .DATA_IN(DATA_IN),
        .ADR_OUT(linear_adr),
        .DATA_OUT(linear_dout),
        .DATA_VALID(linear_done),
        .PARAM_WE(PARAM_WE),
        .PARAM_ADR(PARAM_ADR),
        .PARAM_DIN(PARAM_DIN)
    );

    // --- The inner layer provides all results (address k = result k), they are taken over into the result register
    genvar res, rd;
    generate
        for (res = 0; res < SIZE_OUTPUT; res = res + 1) begin : g_all
            assign linear_adr[res*BITS_RD_PORT +: BITS_RD_PORT] = res;
        end
        // --- The results are read by address from the result register of this layer
        for (rd = 0; rd < NUM_RD; rd = rd + 1) begin : g_rd
            assign DATA_OUT[rd*BITWIDTH +: BITWIDTH] = result_out[ADR_OUT[rd*BITS_RD_PORT +: BITS_RD_PORT]*BITWIDTH +: BITWIDTH];
        end
    endgenerate

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            linear_done_dly <= 1'd1;
            result_pending <= 1'd0;
            out_valid <= 1'd0;
            result_out <= 'd0;
        end else begin
            linear_done_dly <= (EN) ? linear_done : linear_done_dly;
            result_pending <= has_result && !transfer;
            out_valid <= (EN) ? (transfer || (out_valid && linear_done)) : out_valid;
            result_out <= (transfer) ? linear_dout : result_out;
        end
    end

endmodule
