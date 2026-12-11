//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026
// Last Change:     30.11.2026, 15:10:10
// Copied on: 	    §{date_copy_created}
// Module Name:     1D Max-Pooling used in DNN
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Processing:      Combinatorial comparator chain (signed), window w starts at input w*STRIDE
// Dependencies:    None
//
// State: 	        Simulated with Icarus Verilog
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D).
//                  A = [NUM_CHANNELS][NUM_INPUTS], Q = [NUM_CHANNELS][(NUM_INPUTS-KERNEL_SIZE)/STRIDE+1]
//
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of output data (<= BITWIDTH_IN, takes the upper bits)
//                  NUM_INPUTS      --> Sequence length per channel
//                  NUM_CHANNELS    --> Number of channels
//                  KERNEL_SIZE     --> Size of the pooling window (<= NUM_INPUTS)
//                  STRIDE          --> Step between two windows (>= 1), STRIDE = KERNEL_SIZE gives
//                                      windows which do not overlap. No padding and no dilation.
//////////////////////////////////////////////////////////////////////////////////


module MAXPOOLING1D#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer NUM_INPUTS = 4,
    parameter integer NUM_CHANNELS = 1,
    parameter integer KERNEL_SIZE = 2,
    parameter integer STRIDE = 2
)(
    input wire signed [NUM_CHANNELS*NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output wire signed [NUM_CHANNELS*((NUM_INPUTS-KERNEL_SIZE)/STRIDE+1)*BITWIDTH_OUT-1:0] Q
);

    localparam integer NUM_WINDOWS = (NUM_INPUTS - KERNEL_SIZE) / STRIDE + 1;
    localparam integer LAST_IN = NUM_CHANNELS*NUM_INPUTS - 1;
    localparam integer LAST_OUT = NUM_CHANNELS*NUM_WINDOWS - 1;

    genvar c, w, k;
    for(c = 0; c < NUM_CHANNELS; c = c + 1) begin : gen_channel
        for(w = 0; w < NUM_WINDOWS; w = w + 1) begin : gen_window
            wire signed [BITWIDTH_IN-1:0] max_val [0:KERNEL_SIZE-1];
            assign max_val[0] = A[(LAST_IN - (c*NUM_INPUTS + w*STRIDE))*BITWIDTH_IN+:BITWIDTH_IN];

            for(k = 1; k < KERNEL_SIZE; k = k + 1) begin : gen_compare
                wire signed [BITWIDTH_IN-1:0] val;
                assign val = A[(LAST_IN - (c*NUM_INPUTS + w*STRIDE + k))*BITWIDTH_IN+:BITWIDTH_IN];
                assign max_val[k] = (val > max_val[k-1]) ? val : max_val[k-1];
            end

            assign Q[(LAST_OUT - (c*NUM_WINDOWS + w))*BITWIDTH_OUT+:BITWIDTH_OUT] = max_val[KERNEL_SIZE-1][(BITWIDTH_IN-1)-:BITWIDTH_OUT];
        end
    end
endmodule
