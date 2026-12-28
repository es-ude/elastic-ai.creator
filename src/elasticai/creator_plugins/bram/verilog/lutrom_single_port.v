//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     17.02.2023, 23:08:27
// Last Change:     06.12.2026, 09:30:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Read-only memory with constant content (LUT-based)
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v4
// Processing:      Combinatorial read of NUM_PARALLEL consecutive values with one address (ALIGNED = 1:
//                  address of a word of NUM_PARALLEL values). Values beyond ROMWIDTH-1 and while EN is low are 0.
//                  A ROM of more than CHUNK_WORDS words is split into chunks, each read by its own bit-select.
// Dependencies:    None
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
// Data ordering:   LUTROM_DATA: value 0 at the LSB. DOUT: the first value read at the LSB
// Parameters:      BITWIDTH        --> Bitwidth of one value
//                  ROMWIDTH        --> Number of stored values
//                  NUM_PARALLEL    --> Number of values read at once
//                  ALIGNED         --> 1: word-wise addressing, cheaper if only multiples of
//                                      NUM_PARALLEL are read (default: 0)
//                  CHUNK_WORDS     --> Words per chunk (power of two, default: 4096). One huge constant can
//                                      crash the synthesis, so the upper address bits select the chunk
// Localparams:     LUTROM_DATA     --> Content of the memory
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module LUTROM_SINGLE #(
    parameter integer BITWIDTH = 8,
    parameter integer ROMWIDTH = 8,
    parameter integer NUM_PARALLEL = 1,
    parameter integer ALIGNED = 0,
    parameter integer CHUNK_WORDS = 4096
)(
    input wire CLK_RAM,
    input wire EN,
    input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR,
    output wire [NUM_PARALLEL*BITWIDTH-1:0] DOUT
);
    localparam [BITWIDTH * ROMWIDTH -1:0] LUTROM_DATA = { 8'd7, 8'd6, 8'd5, 8'd4, 8'd3, 8'd2, 8'd1, 8'd0 };

    localparam integer ADR_BITS = (ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1;
    localparam integer STRIDE = (ALIGNED != 0) ? NUM_PARALLEL : 1;
    localparam integer NUM_WORDS = (ROMWIDTH + STRIDE - 1) / STRIDE;
    localparam integer NUM_CHUNKS = (NUM_WORDS + CHUNK_WORDS - 1) / CHUNK_WORDS;
    localparam integer CHUNK_BITS = (CHUNK_WORDS > 1) ? $clog2(CHUNK_WORDS) : 1;
    // Values of a chunk including the ones of the last word, which reach into the next chunk
    localparam integer CHUNK_LEN = CHUNK_WORDS * STRIDE + NUM_PARALLEL - STRIDE;
    localparam integer NUM_PAD_CHUNKS = (NUM_CHUNKS - 1) * CHUNK_WORDS * STRIDE + CHUNK_LEN - ROMWIDTH;
    localparam integer NUM_PAD = (NUM_CHUNKS > 1 && NUM_PAD_CHUNKS > 2*NUM_PARALLEL) ? NUM_PAD_CHUNKS : 2*NUM_PARALLEL;
    localparam [(ROMWIDTH + NUM_PAD)*BITWIDTH-1:0] PADDED = { {NUM_PAD*BITWIDTH{1'b0}}, LUTROM_DATA };

    generate
        if (NUM_CHUNKS > 1) begin : g_chunks
            wire [NUM_PARALLEL*BITWIDTH-1:0] chunk_dout [0:NUM_CHUNKS-1];
            wire [CHUNK_BITS-1:0] adr_low = ADR[CHUNK_BITS-1:0];
            wire [ADR_BITS-CHUNK_BITS-1:0] adr_high = ADR[ADR_BITS-1:CHUNK_BITS];
            genvar c;
            for(c = 0; c < NUM_CHUNKS; c = c + 1) begin : g_chunk
                localparam [CHUNK_LEN*BITWIDTH-1:0] CHUNK = PADDED[c*CHUNK_WORDS*STRIDE*BITWIDTH +: CHUNK_LEN*BITWIDTH];
                assign chunk_dout[c] = CHUNK[adr_low*STRIDE*BITWIDTH +: NUM_PARALLEL*BITWIDTH];
            end
            assign DOUT = (EN && adr_high < NUM_CHUNKS) ? chunk_dout[adr_high] : 'd0;
        end else begin : g_single
            assign DOUT = (EN) ? PADDED[ADR*STRIDE*BITWIDTH +: NUM_PARALLEL*BITWIDTH] : 'd0;
        end
    endgenerate
endmodule
