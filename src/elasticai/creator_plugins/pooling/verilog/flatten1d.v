//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026
// Last Change:     30.11.2026, 15:10:10
// Copied on: 	    §{date_copy_created}
// Module Name:     1D Flatten used in DNN
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v0
// Processing:      Combinatorial wiring
// Dependencies:    None
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D).
//                  A = [NUM_CHANNELS][NUM_INPUTS], channel by channel
//
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of output data (<= BITWIDTH_IN, takes the upper bits)
//                  NUM_INPUTS      --> Sequence length per channel
//                  NUM_CHANNELS    --> Number of channels
//////////////////////////////////////////////////////////////////////////////////

module FLATTEN1D#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer NUM_INPUTS = 4,
    parameter integer NUM_CHANNELS = 2
)(
    input wire signed [NUM_CHANNELS*NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output wire signed [NUM_CHANNELS*NUM_INPUTS*BITWIDTH_OUT-1:0] Q
);

    genvar k;
    for(k = 0; k < NUM_CHANNELS*NUM_INPUTS; k = k + 1) begin : gen_value
        assign Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = A[((k+1)*BITWIDTH_IN-1)-:BITWIDTH_OUT];
    end
endmodule
