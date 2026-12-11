//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     11.12.2026
// Last Change:     11.12.2026, 11:50:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Concatenation of two inputs along the last dimension
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v0
// Processing:      Combinatorial wiring
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D).
//                  A = [NUM_CHANNELS][NUM_INPUTS_A], B = [NUM_CHANNELS][NUM_INPUTS_B]
//                  Q = [NUM_CHANNELS][NUM_INPUTS_A + NUM_INPUTS_B]: in each channel the
//                  values of A are followed by the values of B.
//                  A vector without channels is a single channel (NUM_CHANNELS = 1).
//
// Parameters:      BITWIDTH        --> Bitwidth of the data (both inputs and the output)
//                  NUM_CHANNELS    --> Number of channels
//                  NUM_INPUTS_A    --> Sequence length per channel of input A
//                  NUM_INPUTS_B    --> Sequence length per channel of input B
//////////////////////////////////////////////////////////////////////////////////

module CONCATENATE#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_CHANNELS = 1,
    parameter integer NUM_INPUTS_A = 4,
    parameter integer NUM_INPUTS_B = 4
)(
    input wire signed [NUM_CHANNELS*NUM_INPUTS_A*BITWIDTH-1:0] A,
    input wire signed [NUM_CHANNELS*NUM_INPUTS_B*BITWIDTH-1:0] B,
    output wire signed [NUM_CHANNELS*(NUM_INPUTS_A+NUM_INPUTS_B)*BITWIDTH-1:0] Q
);

    localparam integer NUM_OUT = NUM_INPUTS_A + NUM_INPUTS_B;
    localparam integer LAST_A = NUM_CHANNELS*NUM_INPUTS_A - 1;
    localparam integer LAST_B = NUM_CHANNELS*NUM_INPUTS_B - 1;
    localparam integer LAST_Q = NUM_CHANNELS*NUM_OUT - 1;

    genvar c, j;
    for(c = 0; c < NUM_CHANNELS; c = c + 1) begin : gen_channel
        for(j = 0; j < NUM_INPUTS_A; j = j + 1) begin : gen_a
            assign Q[(LAST_Q - (c*NUM_OUT + j))*BITWIDTH+:BITWIDTH] =
                A[(LAST_A - (c*NUM_INPUTS_A + j))*BITWIDTH+:BITWIDTH];
        end
        for(j = 0; j < NUM_INPUTS_B; j = j + 1) begin : gen_b
            assign Q[(LAST_Q - (c*NUM_OUT + NUM_INPUTS_A + j))*BITWIDTH+:BITWIDTH] =
                B[(LAST_B - (c*NUM_INPUTS_B + j))*BITWIDTH+:BITWIDTH];
        end
    end
endmodule
