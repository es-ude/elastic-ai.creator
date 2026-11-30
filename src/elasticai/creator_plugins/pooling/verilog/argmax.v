//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026
// Last Change:     30.11.2026, 15:01:21
// Copied on: 	    §{date_copy_created}
// Module Name:     ArgMax used as output stage of a DNN
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v0
// Processing:      Combinatorial comparator chain (signed)
//                  Only meant after a linear layer, not for the output of CONV1D:
//                  one input vector and one index, no channels
// Dependencies:    None
//
// State: 	        Simulated with Icarus Verilog
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D).
//                  Q is the index in this order
//
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of the index (>= max(1, $clog2(NUM_INPUTS)))
//                  NUM_INPUTS      --> Number of input values
//////////////////////////////////////////////////////////////////////////////////

module ARGMAX#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 2,
    parameter integer NUM_INPUTS = 4
)(
    input wire signed [NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output wire [BITWIDTH_OUT-1:0] Q
);

    wire signed [BITWIDTH_IN-1:0] max_val [0:NUM_INPUTS-1];
    wire [BITWIDTH_OUT-1:0] max_idx [0:NUM_INPUTS-1];
    assign max_val[0] = A[(NUM_INPUTS-1)*BITWIDTH_IN+:BITWIDTH_IN];
    assign max_idx[0] = {BITWIDTH_OUT{1'b0}};

    genvar k;
    for(k = 1; k < NUM_INPUTS; k = k + 1) begin : gen_compare
        wire signed [BITWIDTH_IN-1:0] val;
        wire is_greater;
        assign val = A[(NUM_INPUTS-1-k)*BITWIDTH_IN+:BITWIDTH_IN];
        assign is_greater = val > max_val[k-1];
        assign max_val[k] = is_greater ? val : max_val[k-1];
        assign max_idx[k] = is_greater ? k : max_idx[k-1];
    end

    assign Q = max_idx[NUM_INPUTS-1];
endmodule
