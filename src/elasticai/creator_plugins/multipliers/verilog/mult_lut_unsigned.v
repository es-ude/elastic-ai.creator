//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     13.11.2020 09:22:46
// Last Change:     03.12.2026, 21:23:28
// Copied on: 	    §{date_copy_created}
// Module Name:     LUT-based Multiplier for Unsigned Input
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


module MULT_UNSIGNED#(
    parameter integer BITWIDTH = 6
)(
    input wire [BITWIDTH-1:0]    A,
    input wire [BITWIDTH-1:0]    B,
    output wire [2*BITWIDTH-1:0] Q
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
                    wire [BITWIDTH-1:0] row = A & {BITWIDTH{B[g0]}};
                    if (g0 == 0) begin : g_first
                        assign val[g0] = {{(BITWIDTH){1'b0}}, row};
                    end else begin : g_shift
                        assign val[g0] = {{(BITWIDTH-g0){1'b0}}, row, {(g0){1'b0}}};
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
