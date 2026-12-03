//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     13.11.2020 09:22:46
// Last Change:     03.12.2026, 21:23:28
// Copied on: 	    §{date_copy_created}
// Module Name:     LUT-based Multiplier for Signed Input
// Target Devices:  ASIC, FPGA
// Tool Versions:   1v1
// Description:     LUT-based multiplication with parametrized bitwidth, partial products summed in an adder tree (carry chain)
// Processing:      Direct processing
// Dependencies:    None
//
// State: 	        Adder tree not tested on hardware yet (former array version: System Test done 22.01.2025 on Arty A7-35T)
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//
//////////////////////////////////////////////////////////////////////////////////


module MULT_SIGNED#(
    parameter integer BITWIDTH = 6
)(
    input wire signed [BITWIDTH-1:0]    A,
    input wire signed [BITWIDTH-1:0]    B,
    output wire signed [2*BITWIDTH-1:0] Q
);
    localparam integer WIDTH_Q = 2*BITWIDTH;
    localparam integer NUM_LEVELS = $clog2(BITWIDTH);

    genvar l0, g0;
    generate
        for (l0 = 0; l0 <= NUM_LEVELS; l0 = l0 + 1) begin : g_level
            localparam integer NUM_GROUPS = (BITWIDTH + (1 << l0) - 1) >> l0;
            wire [WIDTH_Q-1:0] val [0:NUM_GROUPS-1];
            if (l0 == 0) begin : g_row
                for (g0 = 0; g0 < BITWIDTH; g0 = g0 + 1) begin : g_group
                    wire [BITWIDTH-2:0] low = A[BITWIDTH-2:0] & {(BITWIDTH-1){B[g0]}};
                    wire high = A[BITWIDTH-1] & B[g0];
                    if (g0 == 0) begin : g_first
                        assign val[g0] = {{(BITWIDTH-1){1'b0}}, 1'b1, ~high, low};
                    end else if (g0 == BITWIDTH-1) begin : g_last
                        assign val[g0] = {1'b1, high, ~low, {(BITWIDTH-1){1'b0}}};
                    end else begin : g_mid
                        assign val[g0] = {{(BITWIDTH-g0){1'b0}}, ~high, low, {(g0){1'b0}}};
                    end
                end
            end else begin : g_tree
                localparam integer NUM_PREV = (BITWIDTH + (1 << (l0-1)) - 1) >> (l0-1);
                for (g0 = 0; g0 < NUM_GROUPS; g0 = g0 + 1) begin : g_group
                    localparam integer OFFSET = (2*g0+1) << (l0-1);
                    if (2*g0+1 < NUM_PREV) begin : g_add
                        assign val[g0] = {g_level[l0-1].val[2*g0][WIDTH_Q-1:OFFSET] + g_level[l0-1].val[2*g0+1][WIDTH_Q-1:OFFSET], g_level[l0-1].val[2*g0][OFFSET-1:0]};
                    end else begin : g_pass
                        assign val[g0] = g_level[l0-1].val[2*g0];
                    end
                end
            end
        end
    endgenerate

    assign Q = g_level[NUM_LEVELS].val[0];

endmodule
