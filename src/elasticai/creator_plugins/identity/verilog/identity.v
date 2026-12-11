//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     11.12.2026
// Last Change:     11.12.2026, 13:20:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Identity used in DNN
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Processing:      Combinatorial wiring, Q = A
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Data ordering:   Same as the input, element 0 is placed at the MSB
//
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of output data (= BITWIDTH_IN)
//                  NUM_INPUTS      --> Number of in/outputs
//////////////////////////////////////////////////////////////////////////////////

module IDENTITY#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer NUM_INPUTS = 1
)(
    input wire signed [NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output wire signed [NUM_INPUTS*BITWIDTH_OUT-1:0] Q
);

    assign Q = A;
endmodule
