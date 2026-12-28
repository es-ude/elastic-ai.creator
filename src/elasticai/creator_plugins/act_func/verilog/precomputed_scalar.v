//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     21.01.2026, 11:21
// Last Change:     12.12.2026, 12:25:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Precomputed Activation Function (SCALAR) used in DNN
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v3
// Processing:      LUT-based processing (table of all input values if there are at least 2^(BITWIDTH_IN-2) steps and up to 10 input bits, else chain of comparators)
// Dependencies:    None
//
// State: 	        Tested successfully (on 28.12.2026)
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
    output wire signed [NUM_INPUTS*BITWIDTH_OUT-1:0] Q
);

    localparam integer NUM_VALUES = 3;
    localparam signed [(NUM_VALUES-1)*BITWIDTH_IN-1:0] VALUES_X = { {(BITWIDTH_IN-3){1'b0}}, 3'b100, {(BITWIDTH_IN-3){1'b1}}, {3'b010}};
    localparam signed [NUM_VALUES*BITWIDTH_OUT-1:0] VALUES_Y = { {(BITWIDTH_OUT-1){1'b0}}, 1'b1, {BITWIDTH_OUT{1'b0}}, {BITWIDTH_OUT{1'b1}}};

    localparam integer USE_ROM = (BITWIDTH_IN <= 10 && NUM_VALUES >= 2**(BITWIDTH_IN-2)) ? 1 : 0;
    localparam integer ROM_SIZE = 2**BITWIDTH_IN;

    // --- Step function: value of the first threshold which is not below the input, else the last value
    function automatic signed [BITWIDTH_OUT-1:0] step_fn(input signed [BITWIDTH_IN-1:0] val);
        integer i;
        reg found;
        reg signed [BITWIDTH_IN-1:0] threshold_i;
        begin
            found = 1'b0;
            step_fn = VALUES_Y[(NUM_VALUES*BITWIDTH_OUT-1) -: BITWIDTH_OUT];
            for (i = 0; i < NUM_VALUES-1; i = i + 1) begin
                threshold_i = VALUES_X[i*BITWIDTH_IN +: BITWIDTH_IN];
                if (!found && val <= threshold_i) begin
                    step_fn = VALUES_Y[i*BITWIDTH_OUT +: BITWIDTH_OUT];
                    found = 1'b1;
                end
            end
        end
    endfunction

    generate
        if (USE_ROM == 1) begin : g_rom
            // --- Table over all input values, the index is the input with the sign bit inverted
            wire signed [BITWIDTH_OUT-1:0] rom [ROM_SIZE-1:0];
            genvar n;
            for (n = 0; n < ROM_SIZE; n = n + 1) begin : g_entry
                assign rom[n] = step_fn(n - ROM_SIZE/2);
            end
            genvar k;
            for (k = 0; k < NUM_INPUTS; k = k + 1) begin : g_input
                wire [BITWIDTH_IN-1:0] selector;
                assign selector = {~A[(k+1)*BITWIDTH_IN-1], A[((k+1)*BITWIDTH_IN-2)-:(BITWIDTH_IN-1)]};
                assign Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = rom[selector];
            end
        end else begin : g_chain
            genvar k;
            for (k = 0; k < NUM_INPUTS; k = k + 1) begin : g_input
                assign Q[k*BITWIDTH_OUT+:BITWIDTH_OUT] = step_fn(A[k*BITWIDTH_IN+:BITWIDTH_IN]);
            end
        end
    endgenerate
endmodule
