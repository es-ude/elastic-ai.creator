//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     02.12.2026, 08:25:49
// Last Change:     04.12.2026, 13:02:05
// Copied on: 	    §{date_copy_created}
// Module Name:     Softmax with precomputed tables, without divider (only inference)
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v3
// Processing:      The rising edge of DO_CALC starts a run. The rows are processed one
//                  after the other. For each row with the maximum m:
//                  e_i = LUT_EXP[m - x_i] (0 beyond the table), S = sum(e_i)
//                  p   = position of the leading one of S
//                  r   = LUT_RECIP[RECIP_ADDR bits of S below its leading one]
//                  y_i = saturate(floor(e_i * r / 2^(SHIFT + p)) + Z_Y)
//                  Both tables are precomputed, LUT_RECIP holds the reciprocal of the
//                  normalized sum 1.f. NUM_INPUTS cycles for the maximum, NUM_INPUTS
//                  cycles for S, one cycle for the look-up of r and NUM_INPUTS cycles
//                  for the outputs with one multiplier MULT_UNSIGNED. A run takes
//                  NUM_ROWS * (3 * NUM_INPUTS + 1) cycles. The input data is read
//                  directly from DATA_IN, which has to be stable during a run.
//                  DATA_VALID is low while EN is low. EN low during a run aborts it,
//                  DATA_VALID stays low until the next complete run.
//                  After reset, DATA_VALID stays low until the first complete run.
//                  NEXT_RDY is the MOD_RDY of the following layer. MOD_RDY is only high if this layer
//                  and all following layers are ready, so the layers are chained without logic in between.
//                  DO_CALC must not depend combinationally on MOD_RDY.
// Dependencies:    MULT_UNSIGNED with BITWIDTH = max(BITS_EXP, BITS_RECIP) from the
//                  multipliers plugin (DSP or LUT, the LUT version needs ADDER_FULL
//                  and ADDER_HALF)
//
// State: 	        Not tested!
// Improvements:    None
//
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D).
//                  Index i = row * NUM_INPUTS + idx is at the bits
//                  [(NUM_VALUES-1-i)*BITWIDTH +: BITWIDTH], rows as in torch.flatten.
//                  LUT_EXP and LUT_RECIP: entry 0 at the LSB
//
// Parameters:      BITWIDTH_IN     --> Bitwidth of input data (signed)
//                  BITWIDTH_OUT    --> Bitwidth of output data (signed)
//                  NUM_INPUTS      --> Number of values in one row (softmax dimension)
//                  NUM_ROWS        --> Number of rows processed in one run
//                  BITS_EXP        --> Bitwidth of the entries in LUT_EXP (unsigned)
//                  BITS_RECIP      --> Bitwidth of the entries in LUT_RECIP (unsigned)
//                  RECIP_ADDR      --> Address bits of LUT_RECIP (2^RECIP_ADDR entries)
//                  SHIFT           --> Right shift of e * r, in addition to p
//                  Z_Y             --> Offset added to the result (zero point of the output)
// Localparams:     NUM_LUT         --> Number of entries in LUT_EXP
//                  LUT_EXP         --> Table e(u) of the exponential function over the
//                                      distance u = max - x, LUT_EXP[0] > 0
//                  LUT_RECIP       --> Table of the reciprocal over the normalized sum
//////////////////////////////////////////////////////////////////////////////////


module SOFTMAX#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer NUM_INPUTS = 3,
    parameter integer NUM_ROWS = 2,
    parameter integer BITS_EXP = 5,
    parameter integer BITS_RECIP = 7,
    parameter integer RECIP_ADDR = 4,
    parameter integer SHIFT = 4,
    parameter integer Z_Y = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [NUM_ROWS*NUM_INPUTS*BITWIDTH_IN-1:0] DATA_IN,
    output reg signed [NUM_ROWS*NUM_INPUTS*BITWIDTH_OUT-1:0] DATA_OUT,
    output wire DATA_VALID
);
    localparam integer NUM_LUT = 14;
    localparam [NUM_LUT*BITS_EXP-1:0] LUT_EXP = { 5'd1, 5'd1, 5'd1, 5'd1, 5'd2, 5'd2, 5'd3, 5'd4, 5'd5, 5'd6, 5'd8, 5'd10, 5'd12, 5'd16 };
    localparam [(2**RECIP_ADDR)*BITS_RECIP-1:0] LUT_RECIP = { 7'd34, 7'd35, 7'd36, 7'd37, 7'd38, 7'd40, 7'd41, 7'd43, 7'd45, 7'd47, 7'd49, 7'd52, 7'd54, 7'd57, 7'd61, 7'd64 };

    localparam integer NUM_VALUES = NUM_ROWS * NUM_INPUTS;
    localparam integer SUM_W = BITS_EXP + $clog2(NUM_INPUTS);
    localparam integer MULT_W = (BITS_EXP > BITS_RECIP) ? BITS_EXP : BITS_RECIP;
    localparam integer BITS_Y = ((2*MULT_W > BITWIDTH_OUT) ? 2*MULT_W : BITWIDTH_OUT) + 2;
    localparam integer BITS_LEAD = (SUM_W > 1) ? $clog2(SUM_W) : 1;
    localparam integer BITS_IDX = (NUM_INPUTS > 1) ? $clog2(NUM_INPUTS) : 1;
    localparam integer BITS_ROW = (NUM_ROWS > 1) ? $clog2(NUM_ROWS) : 1;
    localparam integer BITS_SLOT = (NUM_VALUES > 1) ? $clog2(NUM_VALUES) : 1;
    localparam integer Y_MAX = 2**(BITWIDTH_OUT-1) - 1;
    localparam integer Y_MIN = -(2**(BITWIDTH_OUT-1));
    localparam signed [BITWIDTH_IN-1:0] X_MIN = {1'b1, {(BITWIDTH_IN-1){1'b0}}};
    localparam [1:0] S_MAX = 2'd0, S_SUM = 2'd1, S_NORM = 2'd2, S_WRITE = 2'd3;

    reg calc_delay, calc_start, busy, is_aborted;
    wire rdy_own, start_ok;
    reg [1:0] state;
    reg [BITS_IDX-1:0] cnt_idx;
    reg [BITS_ROW-1:0] cnt_row;
    reg signed [BITWIDTH_IN-1:0] max_val;
    reg [SUM_W-1:0] sum;
    reg [BITS_LEAD-1:0] lead, lead_row;
    reg [BITS_RECIP-1:0] recip;
    integer j;
    wire [BITS_SLOT-1:0] slot;
    wire signed [BITWIDTH_IN-1:0] value;
    wire signed [BITWIDTH_IN:0] distance;
    wire [BITWIDTH_IN-1:0] lut_adr;
    wire last_idx, last_row;
    wire [BITS_EXP-1:0] exp_val;
    wire [SUM_W+RECIP_ADDR-1:0] sum_norm;
    wire [RECIP_ADDR-1:0] recip_adr;
    wire [MULT_W-1:0] mult_a, mult_b;
    wire [2*MULT_W-1:0] mult_q;
    wire signed [BITS_Y-1:0] y_full;
    wire [BITWIDTH_OUT-1:0] y_sat;

    assign rdy_own = !busy;
    assign DATA_VALID = EN && rdy_own && !is_aborted;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign last_idx = (cnt_idx == NUM_INPUTS - 1);
    assign last_row = (cnt_row == NUM_ROWS - 1);

    assign slot = NUM_VALUES - 1 - (cnt_row * NUM_INPUTS + cnt_idx);
    assign value = DATA_IN[slot*BITWIDTH_IN +: BITWIDTH_IN];
    assign distance = max_val - value;
    assign lut_adr = distance[BITWIDTH_IN-1:0];
    assign exp_val = (lut_adr < NUM_LUT) ? LUT_EXP[lut_adr*BITS_EXP +: BITS_EXP] : 'd0;

    always@(*) begin
        lead = 'd0;
        for(j = 0; j < SUM_W; j = j + 1) begin
            if(sum[j]) lead = j;
        end
    end
    assign sum_norm = {sum, {RECIP_ADDR{1'b0}}} << (SUM_W - 1 - lead);
    assign recip_adr = sum_norm[SUM_W+RECIP_ADDR-2 -: RECIP_ADDR];

    assign mult_a = exp_val;
    assign mult_b = recip;
    assign y_full = $signed({2'b00, mult_q >> (SHIFT + lead_row)}) + Z_Y;
    assign y_sat = (y_full > Y_MAX) ? Y_MAX : ((y_full < Y_MIN) ? Y_MIN : y_full[BITWIDTH_OUT-1:0]);

    MULT_UNSIGNED#(
        .BITWIDTH(MULT_W)
    ) MULT_UNIT (
        .A(mult_a),
        .B(mult_b),
        .Q(mult_q)
    );

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            calc_delay <= 1'd1;
            calc_start <= 1'd0;
            busy <= 1'd0;
            is_aborted <= 1'd1;
            state <= S_MAX;
            cnt_idx <= 'd0;
            cnt_row <= 'd0;
            max_val <= X_MIN;
            sum <= 'd0;
            lead_row <= 'd0;
            recip <= 'd0;
            DATA_OUT <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;

            if(EN && busy) begin
                case(state)
                    S_MAX: begin
                        max_val <= (value > max_val) ? value : max_val;
                        sum <= 'd0;
                        cnt_idx <= (last_idx) ? 'd0 : cnt_idx + 'd1;
                        state <= (last_idx) ? S_SUM : S_MAX;
                    end
                    S_SUM: begin
                        sum <= sum + exp_val;
                        cnt_idx <= (last_idx) ? 'd0 : cnt_idx + 'd1;
                        state <= (last_idx) ? S_NORM : S_SUM;
                    end
                    S_NORM: begin
                        lead_row <= lead;
                        recip <= LUT_RECIP[recip_adr*BITS_RECIP +: BITS_RECIP];
                        state <= S_WRITE;
                    end
                    S_WRITE: begin
                        DATA_OUT[slot*BITWIDTH_OUT +: BITWIDTH_OUT] <= y_sat;
                        cnt_idx <= (last_idx) ? 'd0 : cnt_idx + 'd1;
                        if(last_idx) begin
                            state <= S_MAX;
                            max_val <= X_MIN;
                            cnt_row <= (last_row) ? 'd0 : cnt_row + 'd1;
                            busy <= !last_row;
                        end
                    end
                endcase
            end else begin
                busy <= EN && !busy && calc_start;
                is_aborted <= (busy) ? !EN : (calc_start && !EN) || (is_aborted && !(EN && calc_start));
                state <= S_MAX;
                cnt_idx <= 'd0;
                cnt_row <= 'd0;
                max_val <= X_MIN;
                sum <= 'd0;
            end
        end
    end
endmodule
