//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026
// Last Change:     12.12.2026, 12:10:00
// Copied on: 	    §{date_copy_created}
// Module Name:     ArgMax used as output stage of a DNN, serial version
// Target Devices:  ASIC / FPGA
// Tool Versions:   2v0
// Processing:      The rising edge of DO_CALC starts a run, one value per cycle is read (SIZE_INPUT cycles), one comparator. Handshake (DATA_VALID, MOD_RDY, NEXT_RDY, abort with EN low) see README.
//                  Only after a linear layer (one input vector, no channels).
// Dependencies:    None
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D), so the address a of the
//                  read port is the element SIZE_INPUT-1-a of the software layer. The index is the one of the
//                  software layer, the lowest index wins on ties.
// Data ports:      ADR_IN          --> (out) address of the input value, $clog2(SIZE_INPUT + 1) bits wide
//                  DATA_IN         --> (in) input value of the address, combinational read, valid in the cycle of
//                                      the address
//                  ADR_OUT         --> (in) NUM_RD addresses of results, one bit each (there is only the result 0)
//                  DATA_OUT        --> (out) NUM_RD times the index, combinational read, valid with DATA_VALID
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of the index (>= max(1, $clog2(SIZE_INPUT)))
//                  SIZE_INPUT      --> Number of input values
//                  NUM_RD          --> Number of results which are read per cycle with ADR_OUT (= NUM_MULT of the
//                                      layer behind, or the number of words which are read from the network)
//////////////////////////////////////////////////////////////////////////////////

module ARGMAX#(
    parameter integer BITWIDTH = 8,
    parameter integer BITWIDTH_OUT = 2,
    parameter integer SIZE_INPUT = 4,
    parameter integer NUM_RD = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [$clog2(SIZE_INPUT + 1)-1:0] ADR_IN,
    input wire signed [BITWIDTH-1:0] DATA_IN,
    input wire [NUM_RD-1:0] ADR_OUT,
    output wire [NUM_RD*BITWIDTH_OUT-1:0] DATA_OUT,
    output wire DATA_VALID
);
    localparam integer BITS_ADR = $clog2(SIZE_INPUT + 1);

    reg busy, done, do_calc_dly;
    reg [BITS_ADR-1:0] cnt;
    reg signed [BITWIDTH-1:0] best_val;
    reg [BITWIDTH_OUT-1:0] best_idx;
    wire start_req, ready, start, is_better, is_last;

    assign start_req = EN && DO_CALC && !do_calc_dly;
    assign ready = !busy && NEXT_RDY;
    assign start = start_req && ready;
    assign MOD_RDY = ready && !start_req;
    assign DATA_VALID = EN && done;
    assign ADR_IN = cnt;
    assign is_last = (cnt == SIZE_INPUT - 1);
    assign is_better = (cnt == 'd0) || (DATA_IN >= best_val);

    genvar rd;
    generate
        for (rd = 0; rd < NUM_RD; rd = rd + 1) begin : g_rd
            assign DATA_OUT[rd*BITWIDTH_OUT +: BITWIDTH_OUT] = best_idx;
        end
    endgenerate

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            busy <= 1'b0;
            done <= 1'b0;
            do_calc_dly <= 1'b0;
            cnt <= 'd0;
            best_val <= 'sd0;
            best_idx <= 'd0;
        end else begin
            do_calc_dly <= (EN) ? DO_CALC : do_calc_dly;
            if(busy) begin
                if(EN) begin
                    if(is_better) begin
                        best_val <= DATA_IN;
                        best_idx <= SIZE_INPUT - 1 - cnt;
                    end
                    cnt <= (is_last) ? 'd0 : cnt + 'd1;
                    busy <= !is_last;
                    done <= is_last;
                end else begin
                    busy <= 1'b0;
                    cnt <= 'd0;
                end
            end else if(start) begin
                busy <= 1'b1;
                done <= 1'b0;
            end
        end
    end
endmodule
