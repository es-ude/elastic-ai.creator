//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     02.12.2026, 15:31:46
// Last Change:     02.12.2026, 16:22:33
// Copied on: 	    §{date_copy_created}
// Module Name:     Read-only memory with constant content (LUT-based) and two read ports
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Processing:      Combinatorial read of NUM_PARALLEL_A values at port A and NUM_PARALLEL_B values
//                  at port B, both from the same content. ALIGNED_x = 0: the values start at value
//                  ADR_x. ALIGNED_x = 1: ADR_x is the index of a word of NUM_PARALLEL_x values, they
//                  start at value ADR_x * NUM_PARALLEL_x. Values beyond ROMWIDTH-1 and all values
//                  while EN is low are 0.
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Data ordering:   LUTROM_DATA: value 0 at the LSB. DOUT_x: the first value read at the MSB
// Parameters:      BITWIDTH        --> Bitwidth of one value
//                  ROMWIDTH        --> Number of stored values
//                  NUM_PARALLEL_A  --> Number of values read at once at port A
//                  ALIGNED_A       --> 1: word-wise addressing at port A (default: 0)
//                  NUM_PARALLEL_B  --> Number of values read at once at port B
//                  ALIGNED_B       --> 1: word-wise addressing at port B (default: 0)
// Localparams:     LUTROM_DATA     --> Content of the memory
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module LUTROM_DUAL #(
    parameter integer BITWIDTH = 8,
    parameter integer ROMWIDTH = 8,
    parameter integer NUM_PARALLEL_A = 1,
    parameter integer ALIGNED_A = 0,
    parameter integer NUM_PARALLEL_B = 1,
    parameter integer ALIGNED_B = 0
)(
    input wire CLK_RAM,
    input wire EN,
    input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR_A,
    output wire [NUM_PARALLEL_A*BITWIDTH-1:0] DOUT_A,
    input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR_B,
    output wire [NUM_PARALLEL_B*BITWIDTH-1:0] DOUT_B
);
    localparam [BITWIDTH * ROMWIDTH -1:0] LUTROM_DATA = { 8'd7, 8'd6, 8'd5, 8'd4, 8'd3, 8'd2, 8'd1, 8'd0 };

    localparam integer NUM_WORDS_A = (ROMWIDTH + NUM_PARALLEL_A - 1) / NUM_PARALLEL_A;
    localparam integer NUM_WORDS_B = (ROMWIDTH + NUM_PARALLEL_B - 1) / NUM_PARALLEL_B;

    genvar k;
    generate
        if (ALIGNED_A != 0) begin : g_aligned_a
            wire [NUM_WORDS_A*NUM_PARALLEL_A*BITWIDTH-1:0] padded_data;
            wire [NUM_PARALLEL_A*BITWIDTH-1:0] word;
            assign padded_data = LUTROM_DATA;
            assign word = (EN && ADR_A < NUM_WORDS_A) ? padded_data[ADR_A*NUM_PARALLEL_A*BITWIDTH +: NUM_PARALLEL_A*BITWIDTH] : 'd0;
            for(k = 0; k < NUM_PARALLEL_A; k = k + 1) begin : g_out
                assign DOUT_A[(NUM_PARALLEL_A-1-k)*BITWIDTH +: BITWIDTH] = word[k*BITWIDTH +: BITWIDTH];
            end
        end else begin : g_unaligned_a
            for(k = 0; k < NUM_PARALLEL_A; k = k + 1) begin : g_out
                wire [31:0] adr_k;
                assign adr_k = ADR_A + k;
                assign DOUT_A[(NUM_PARALLEL_A-1-k)*BITWIDTH +: BITWIDTH] =
                    (EN && adr_k < ROMWIDTH) ? LUTROM_DATA[adr_k*BITWIDTH +: BITWIDTH] : 'd0;
            end
        end

        if (ALIGNED_B != 0) begin : g_aligned_b
            wire [NUM_WORDS_B*NUM_PARALLEL_B*BITWIDTH-1:0] padded_data;
            wire [NUM_PARALLEL_B*BITWIDTH-1:0] word;
            assign padded_data = LUTROM_DATA;
            assign word = (EN && ADR_B < NUM_WORDS_B) ? padded_data[ADR_B*NUM_PARALLEL_B*BITWIDTH +: NUM_PARALLEL_B*BITWIDTH] : 'd0;
            for(k = 0; k < NUM_PARALLEL_B; k = k + 1) begin : g_out
                assign DOUT_B[(NUM_PARALLEL_B-1-k)*BITWIDTH +: BITWIDTH] = word[k*BITWIDTH +: BITWIDTH];
            end
        end else begin : g_unaligned_b
            for(k = 0; k < NUM_PARALLEL_B; k = k + 1) begin : g_out
                wire [31:0] adr_k;
                assign adr_k = ADR_B + k;
                assign DOUT_B[(NUM_PARALLEL_B-1-k)*BITWIDTH +: BITWIDTH] =
                    (EN && adr_k < ROMWIDTH) ? LUTROM_DATA[adr_k*BITWIDTH +: BITWIDTH] : 'd0;
            end
        end
    endgenerate
endmodule
