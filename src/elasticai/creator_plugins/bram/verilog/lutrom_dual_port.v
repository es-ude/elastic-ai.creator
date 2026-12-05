//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     02.12.2026, 15:31:46
// Last Change:     06.12.2026, 09:30:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Read-only memory with constant content (LUT-based) and two read ports
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v4
// Processing:      Combinatorial read of NUM_PARALLEL_x consecutive values at each port (ALIGNED_x = 1:
//                  address of a word). Values beyond ROMWIDTH-1 and while EN is low are 0.
//                  A ROM of more than CHUNK_WORDS words is split into chunks, each read by its own bit-select.
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Data ordering:   LUTROM_DATA: value 0 at the LSB. DOUT_x: the first value read at the LSB
// Parameters:      BITWIDTH        --> Bitwidth of one value
//                  ROMWIDTH        --> Number of stored values
//                  NUM_PARALLEL_A  --> Number of values read at once at port A
//                  ALIGNED_A       --> 1: word-wise addressing at port A (default: 0)
//                  NUM_PARALLEL_B  --> Number of values read at once at port B
//                  ALIGNED_B       --> 1: word-wise addressing at port B (default: 0)
//                  CHUNK_WORDS     --> Words per chunk (power of two, default: 4096). One huge constant can
//                                      crash the synthesis, so the upper address bits select the chunk
// Localparams:     LUTROM_DATA     --> Content of the memory
//////////////////////////////////////////////////////////////////////////////////


module LUTROM_DUAL #(
    parameter integer BITWIDTH = 8,
    parameter integer ROMWIDTH = 8,
    parameter integer NUM_PARALLEL_A = 1,
    parameter integer ALIGNED_A = 0,
    parameter integer NUM_PARALLEL_B = 1,
    parameter integer ALIGNED_B = 0,
    parameter integer CHUNK_WORDS = 4096
)(
    input wire CLK_RAM,
    input wire EN,
    input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR_A,
    output wire [NUM_PARALLEL_A*BITWIDTH-1:0] DOUT_A,
    input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR_B,
    output wire [NUM_PARALLEL_B*BITWIDTH-1:0] DOUT_B
);
    localparam [BITWIDTH * ROMWIDTH -1:0] LUTROM_DATA = { 8'd7, 8'd6, 8'd5, 8'd4, 8'd3, 8'd2, 8'd1, 8'd0 };

    localparam integer ADR_BITS = (ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1;
    localparam integer CHUNK_BITS = (CHUNK_WORDS > 1) ? $clog2(CHUNK_WORDS) : 1;
    localparam integer STRIDE_A = (ALIGNED_A != 0) ? NUM_PARALLEL_A : 1;
    localparam integer STRIDE_B = (ALIGNED_B != 0) ? NUM_PARALLEL_B : 1;
    localparam integer NUM_CHUNKS_A = ((ROMWIDTH + STRIDE_A - 1) / STRIDE_A + CHUNK_WORDS - 1) / CHUNK_WORDS;
    localparam integer NUM_CHUNKS_B = ((ROMWIDTH + STRIDE_B - 1) / STRIDE_B + CHUNK_WORDS - 1) / CHUNK_WORDS;
    // Values of a chunk including the ones of the last word, which reach into the next chunk
    localparam integer CHUNK_LEN_A = CHUNK_WORDS * STRIDE_A + NUM_PARALLEL_A - STRIDE_A;
    localparam integer CHUNK_LEN_B = CHUNK_WORDS * STRIDE_B + NUM_PARALLEL_B - STRIDE_B;
    localparam integer NUM_PAD_CHUNKS_A = (NUM_CHUNKS_A - 1) * CHUNK_WORDS * STRIDE_A + CHUNK_LEN_A - ROMWIDTH;
    localparam integer NUM_PAD_CHUNKS_B = (NUM_CHUNKS_B - 1) * CHUNK_WORDS * STRIDE_B + CHUNK_LEN_B - ROMWIDTH;
    localparam integer NUM_PAD_MIN = 2 * ((NUM_PARALLEL_A > NUM_PARALLEL_B) ? NUM_PARALLEL_A : NUM_PARALLEL_B);
    localparam integer NUM_PAD_CHUNKS = (NUM_PAD_CHUNKS_A > NUM_PAD_CHUNKS_B) ? NUM_PAD_CHUNKS_A : NUM_PAD_CHUNKS_B;
    localparam integer NUM_PAD = (NUM_PAD_CHUNKS > NUM_PAD_MIN) ? NUM_PAD_CHUNKS : NUM_PAD_MIN;
    localparam [(ROMWIDTH + NUM_PAD)*BITWIDTH-1:0] PADDED = { {NUM_PAD*BITWIDTH{1'b0}}, LUTROM_DATA };

    generate
        if (NUM_CHUNKS_A > 1) begin : g_chunks_a
            wire [NUM_PARALLEL_A*BITWIDTH-1:0] chunk_dout [0:NUM_CHUNKS_A-1];
            wire [CHUNK_BITS-1:0] adr_low = ADR_A[CHUNK_BITS-1:0];
            wire [ADR_BITS-CHUNK_BITS-1:0] adr_high = ADR_A[ADR_BITS-1:CHUNK_BITS];
            genvar c;
            for(c = 0; c < NUM_CHUNKS_A; c = c + 1) begin : g_chunk
                localparam [CHUNK_LEN_A*BITWIDTH-1:0] CHUNK = PADDED[c*CHUNK_WORDS*STRIDE_A*BITWIDTH +: CHUNK_LEN_A*BITWIDTH];
                assign chunk_dout[c] = CHUNK[adr_low*STRIDE_A*BITWIDTH +: NUM_PARALLEL_A*BITWIDTH];
            end
            assign DOUT_A = (EN && adr_high < NUM_CHUNKS_A) ? chunk_dout[adr_high] : 'd0;
        end else begin : g_single_a
            assign DOUT_A = EN ? PADDED[ADR_A*STRIDE_A*BITWIDTH +: NUM_PARALLEL_A*BITWIDTH] : 'd0;
        end

        if (NUM_CHUNKS_B > 1) begin : g_chunks_b
            wire [NUM_PARALLEL_B*BITWIDTH-1:0] chunk_dout [0:NUM_CHUNKS_B-1];
            wire [CHUNK_BITS-1:0] adr_low = ADR_B[CHUNK_BITS-1:0];
            wire [ADR_BITS-CHUNK_BITS-1:0] adr_high = ADR_B[ADR_BITS-1:CHUNK_BITS];
            genvar c;
            for(c = 0; c < NUM_CHUNKS_B; c = c + 1) begin : g_chunk
                localparam [CHUNK_LEN_B*BITWIDTH-1:0] CHUNK = PADDED[c*CHUNK_WORDS*STRIDE_B*BITWIDTH +: CHUNK_LEN_B*BITWIDTH];
                assign chunk_dout[c] = CHUNK[adr_low*STRIDE_B*BITWIDTH +: NUM_PARALLEL_B*BITWIDTH];
            end
            assign DOUT_B = (EN && adr_high < NUM_CHUNKS_B) ? chunk_dout[adr_high] : 'd0;
        end else begin : g_single_b
            assign DOUT_B = EN ? PADDED[ADR_B*STRIDE_B*BITWIDTH +: NUM_PARALLEL_B*BITWIDTH] : 'd0;
        end
    endgenerate
endmodule
