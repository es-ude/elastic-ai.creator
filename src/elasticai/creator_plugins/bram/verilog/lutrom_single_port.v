//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     17.02.2023, 23:08:27
// Last Change:     02.12.2026, 16:22:33
// Copied on: 	    §{date_copy_created}
// Module Name:     Read-only memory with constant content (LUT-based)
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Processing:      Combinatorial read of NUM_PARALLEL consecutive values. ALIGNED = 0: they start
//                  at value ADR. ALIGNED = 1: ADR is the index of a word of NUM_PARALLEL values, they
//                  start at value ADR * NUM_PARALLEL. Values beyond ROMWIDTH-1 and all values while
//                  EN is low are 0.
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Data ordering:   LUTROM_DATA: value 0 at the LSB. DOUT: the first value read at the MSB
// Parameters:      BITWIDTH        --> Bitwidth of one value
//                  ROMWIDTH        --> Number of stored values
//                  NUM_PARALLEL    --> Number of values read at once
//                  ALIGNED         --> 1: word-wise addressing, cheaper if only multiples of
//                                      NUM_PARALLEL are read (default: 0)
// Localparams:     LUTROM_DATA     --> Content of the memory
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module LUTROM #(
    parameter integer BITWIDTH = 8,
    parameter integer ROMWIDTH = 8,
    parameter integer NUM_PARALLEL = 1,
    parameter integer ALIGNED = 0
)(
    input wire CLK_RAM,
    input wire EN,
    input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR,
    output wire [NUM_PARALLEL*BITWIDTH-1:0] DOUT
);
    localparam [BITWIDTH * ROMWIDTH -1:0] LUTROM_DATA = { 8'd7, 8'd6, 8'd5, 8'd4, 8'd3, 8'd2, 8'd1, 8'd0 };

    localparam integer NUM_WORDS = (ROMWIDTH + NUM_PARALLEL - 1) / NUM_PARALLEL;

    genvar k;
    generate
        if (ALIGNED != 0) begin : g_aligned
            wire [NUM_WORDS*NUM_PARALLEL*BITWIDTH-1:0] padded_data;
            wire [NUM_PARALLEL*BITWIDTH-1:0] word;
            assign padded_data = LUTROM_DATA;
            assign word = (EN && ADR < NUM_WORDS) ? padded_data[ADR*NUM_PARALLEL*BITWIDTH +: NUM_PARALLEL*BITWIDTH] : 'd0;
            for(k = 0; k < NUM_PARALLEL; k = k + 1) begin : g_out
                assign DOUT[(NUM_PARALLEL-1-k)*BITWIDTH +: BITWIDTH] = word[k*BITWIDTH +: BITWIDTH];
            end
        end else begin : g_unaligned
            for(k = 0; k < NUM_PARALLEL; k = k + 1) begin : g_out
                wire [31:0] adr_k;
                assign adr_k = ADR + k;
                assign DOUT[(NUM_PARALLEL-1-k)*BITWIDTH +: BITWIDTH] =
                    (EN && adr_k < ROMWIDTH) ? LUTROM_DATA[adr_k*BITWIDTH +: BITWIDTH] : 'd0;
            end
        end
    endgenerate
endmodule
