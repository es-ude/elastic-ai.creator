//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     21.01.2026, 11:21
// Last Change:     02.12.2026, 20:46:46
// Copied on: 	    §{date_copy_created}
// Module Name:     Precomputed Activation Function (SCALAR) used in DNN
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Processing:      LUT-based processing
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of output data
//                  NUM_INPUTS      --> Number of in/outputs
//////////////////////////////////////////////////////////////////////////////////


module ACT_PRECOMPUTED_SCALAR #(
    parameter integer BITWIDTH_IN  = 4,
    parameter integer BITWIDTH_OUT = 4,
    parameter integer NUM_INPUTS = 1
)(
    input  wire signed [NUM_INPUTS*BITWIDTH_IN-1:0]  A,
    output reg  signed [NUM_INPUTS*BITWIDTH_OUT-1:0] Q
);

    localparam integer NUM_VALUES = 3;
    localparam signed [(NUM_VALUES-1)*BITWIDTH_IN-1:0] VALUES_X = { {(BITWIDTH_IN-3){1'b0}}, 3'b100, {(BITWIDTH_IN-3){1'b1}}, {3'b010}};
    localparam signed [NUM_VALUES*BITWIDTH_OUT-1:0] VALUES_Y = { {(BITWIDTH_OUT-1){1'b0}}, 1'b1, {BITWIDTH_OUT{1'b0}}, {BITWIDTH_OUT{1'b1}}};

    integer i, k;
    reg found;
    reg signed [BITWIDTH_IN-1:0] val_i;
    reg signed [BITWIDTH_IN-1:0]  threshold_i;
    reg signed [BITWIDTH_OUT-1:0] value_i;

    always @(*) begin
        for (k = 0; k < NUM_INPUTS; k = k + 1) begin
            found = 1'b0;
            val_i = A[k*BITWIDTH_IN+:BITWIDTH_IN];
            Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = VALUES_Y[(NUM_VALUES*BITWIDTH_OUT-1) -: BITWIDTH_OUT];
            for (i = 0; i < NUM_VALUES-1; i = i + 1) begin
                threshold_i = VALUES_X[i*BITWIDTH_IN +: BITWIDTH_IN];
                value_i     = VALUES_Y[i*BITWIDTH_OUT +: BITWIDTH_OUT];
                if (!found && val_i <= threshold_i) begin
                    Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = value_i;
                    found = 1'b1;
                end
            end
        end
    end
endmodule
