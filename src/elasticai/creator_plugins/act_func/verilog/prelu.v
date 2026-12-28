//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     22.01.2026, 08:20:44
// Last Change:     29.11.2026, 15:09:34
// Copied on: 	    §{date_copy_created}
// Module Name:     Programmable ReLU-Activation Function
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Processing:      Multiplication for negative values with truncation
// Dependencies:    None
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
// Parameters:      BITWIDTH_IN --> Bitwidth of input data
//                  BITWIDTH_OUT--> Bitwidth of output data
//                  NUM_INPUTS  --> Number of in/outputs
// Localparams:     FRACWIDTH   --> Number of fraction bits of the data and the slope
//                  SCALING     --> Slope for negative values as integer (slope = SCALING / 2^FRACWIDTH)
//////////////////////////////////////////////////////////////////////////////////


module ACT_PRELU#(
    parameter integer BITWIDTH_IN = 4,
    parameter integer BITWIDTH_OUT = 4,
    parameter integer NUM_INPUTS = 1
)(
    input wire signed [NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output reg signed [NUM_INPUTS*BITWIDTH_OUT-1:0] Q
);
    localparam integer FRACWIDTH = 2;
    localparam integer SCALING = 2;
    integer k;

    reg signed [BITWIDTH_IN-1:0] val;
    reg signed [2*BITWIDTH_IN-1:0] step;
    always@(*) begin
        for(k=0; k < NUM_INPUTS; k = k + 1) begin
            val = A[k*BITWIDTH_IN+:BITWIDTH_IN];
            if(val[BITWIDTH_IN-1]) begin
                step = (val * SCALING);
                Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = step[FRACWIDTH+:BITWIDTH_OUT];
            end else begin
                step = 'sd0;
                Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = val;
            end
        end
    end
endmodule
