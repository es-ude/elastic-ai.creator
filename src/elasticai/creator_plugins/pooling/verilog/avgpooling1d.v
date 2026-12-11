//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026
// Last Change:     11.12.2026, 11:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     1D Average-Pooling used in DNN (FxP and integer-only)
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Processing:      Combinatorial: sum, requantization (floor) and saturation
//                  Q = sat(floor((sum(A) - KERNEL_SIZE*Z_X) * M_Q / 2^M_Q_SHIFT) + Z_Y)
//                  Window w starts at input w*STRIDE, there is no padding. Values which do not
//                  fill a window are ignored. KERNEL_SIZE = NUM_INPUTS is the global average.
//                  STRIDE = KERNEL_SIZE gives windows which do not overlap.
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D).
//                  A = [NUM_CHANNELS][NUM_INPUTS], Q = [NUM_CHANNELS][(NUM_INPUTS-KERNEL_SIZE)/STRIDE+1]
//
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data
//                  BITWIDTH_OUT    --> Bitwidth of output data
//                  NUM_INPUTS      --> Sequence length per channel
//                  NUM_CHANNELS    --> Number of channels
//                  KERNEL_SIZE     --> Size of the pooling window (<= NUM_INPUTS)
//                  STRIDE          --> Step between two windows (>= 1)
//                  Z_X             --> Zero point of input data (FxP: 0)
//                  Z_Y             --> Zero point of output data (FxP: 0)
//                  M_Q             --> Unsigned multiplier of the scale (>= 0)
//                  M_Q_SHIFT       --> Right shift of the scale (>= 0)
//////////////////////////////////////////////////////////////////////////////////


module AVGPOOLING1D#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer NUM_INPUTS = 4,
    parameter integer NUM_CHANNELS = 1,
    parameter integer KERNEL_SIZE = 4,
    parameter integer STRIDE = 4,
    parameter integer Z_X = 0,
    parameter integer Z_Y = 0,
    parameter integer M_Q = 1,
    parameter integer M_Q_SHIFT = 2
)(
    input wire signed [NUM_CHANNELS*NUM_INPUTS*BITWIDTH_IN-1:0] A,
    output wire signed [NUM_CHANNELS*((NUM_INPUTS-KERNEL_SIZE)/STRIDE+1)*BITWIDTH_OUT-1:0] Q
);

    localparam integer NUM_WINDOWS = (NUM_INPUTS - KERNEL_SIZE) / STRIDE + 1;
    localparam integer LAST_IN = NUM_CHANNELS*NUM_INPUTS - 1;
    localparam integer LAST_OUT = NUM_CHANNELS*NUM_WINDOWS - 1;
    // Sum of KERNEL_SIZE values of (x - Z_X), each needs BITWIDTH_IN+1 bits
    localparam integer ACC_WIDTH = BITWIDTH_IN + 1 + $clog2(KERNEL_SIZE);
    // Signed width of the positive multiplier: bit length of M_Q plus sign bit
    localparam integer MQ_WIDTH = $clog2(M_Q + 1) + 1;
    localparam integer PROD_WIDTH = ACC_WIDTH + MQ_WIDTH;
    // One additional bit for adding the (BITWIDTH_OUT-bit) output zero point
    localparam integer OUT_WIDTH = ((PROD_WIDTH > BITWIDTH_OUT) ? PROD_WIDTH : BITWIDTH_OUT) + 2;

    localparam signed [OUT_WIDTH-1:0] SAT_MAX = {{(OUT_WIDTH-BITWIDTH_OUT+1){1'b0}}, {(BITWIDTH_OUT-1){1'b1}}};
    localparam signed [OUT_WIDTH-1:0] SAT_MIN = ~SAT_MAX;

    wire signed [ACC_WIDTH-1:0] sum_offset;
    wire signed [MQ_WIDTH-1:0] scale;
    wire signed [BITWIDTH_OUT-1:0] zero_out;
    assign sum_offset = KERNEL_SIZE * Z_X;
    assign scale = M_Q;
    assign zero_out = Z_Y;

    genvar c, w, k;
    for(c = 0; c < NUM_CHANNELS; c = c + 1) begin : gen_channel
        for(w = 0; w < NUM_WINDOWS; w = w + 1) begin : gen_window
            // --- Accumulation over the window
            wire signed [ACC_WIDTH-1:0] acc [0:KERNEL_SIZE-1];
            wire signed [BITWIDTH_IN-1:0] first;
            assign first = A[(LAST_IN - (c*NUM_INPUTS + w*STRIDE))*BITWIDTH_IN+:BITWIDTH_IN];
            assign acc[0] = first;

            for(k = 1; k < KERNEL_SIZE; k = k + 1) begin : gen_sum
                wire signed [BITWIDTH_IN-1:0] val;
                assign val = A[(LAST_IN - (c*NUM_INPUTS + w*STRIDE + k))*BITWIDTH_IN+:BITWIDTH_IN];
                assign acc[k] = acc[k-1] + val;
            end

            // --- Requantization: the arithmetic shift rounds towards minus infinity
            wire signed [ACC_WIDTH-1:0] diff;
            wire signed [PROD_WIDTH-1:0] product, quotient;
            assign diff = acc[KERNEL_SIZE-1] - sum_offset;
            assign product = diff * scale;
            assign quotient = product >>> M_Q_SHIFT;

            // --- Adding the output zero point and clamping
            wire signed [OUT_WIDTH-1:0] shifted;
            assign shifted = quotient + zero_out;
            assign Q[(LAST_OUT - (c*NUM_WINDOWS + w))*BITWIDTH_OUT+:BITWIDTH_OUT] =
                (shifted > SAT_MAX) ? SAT_MAX[BITWIDTH_OUT-1:0] :
                ((shifted < SAT_MIN) ? SAT_MIN[BITWIDTH_OUT-1:0] : shifted[BITWIDTH_OUT-1:0]);
        end
    end
endmodule
