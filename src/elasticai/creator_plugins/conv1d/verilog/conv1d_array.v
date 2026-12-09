//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026, 19:18:28
// Last Change:     07.12.2026, 08:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     1D convolution layer (only inference, no padding)
// Target Devices:  FPGA
// Tool Versions:   1v3
// Processing:      The rising edge of DO_CALC starts a run. One MAC core computes all
//                  output values one after the other: for each output channel the
//                  L_OUT = (LENGTH - KERNEL_SIZE) / STRIDE + 1 positions. In every
//                  cycle each multiplier reads its value directly from DATA_IN, the
//                  input data is neither copied nor buffered. The read address of
//                  each multiplier is a register that is advanced by constant steps.
//                  DATA_IN has to be stable during a run. A run takes
//                  CH_OUT * L_OUT * CH_IN * KERNEL_SIZE / NUM_MULT + 2 cycles.
//                  DATA_VALID is low while EN is low. EN low during a run aborts
//                  it, DATA_VALID stays low until the next complete run.
//                  After reset, DATA_VALID stays low until the first complete run.
//                  NEXT_RDY is the MOD_RDY of the following layer. MOD_RDY is only high if this layer
//                  and all following layers are ready, so the layers are chained without logic in between.
//                  DO_CALC must not depend combinationally on MOD_RDY.
// Dependencies:    MAC core, multipliers (DSP, LUT)
//
// State: 	        Not tested!
// Improvements:    None
//
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY).
//                  DATA_IN  = [CH_IN][LENGTH], channel by channel
//                  DATA_OUT = [CH_OUT][L_OUT], channel by channel
//                  WEIGHTS  = [CH_OUT][CH_IN][KERNEL_SIZE]
//
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  LENGTH          --> Number of input values per input channel
//                  CH_IN           --> Number of input channels
//                  CH_OUT          --> Number of output channels
//                  KERNEL_SIZE     --> Length of the filter kernel
//                  STRIDE          --> Step between two window positions
//                  NUM_MULT        --> Number of multiplier units used in the MAC,
//                                      CH_IN * KERNEL_SIZE has to be divisible by it
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
// Localparams:     BITS_OVERSIZE   --> Bits for oversizing the accumulator of the MAC, depends on the
//                                      weights and bias (default: worst case)
//////////////////////////////////////////////////////////////////////////////////


module CONV1D_ARRAY#(
    parameter integer BITWIDTH = 8,
    parameter integer LENGTH = 6,
    parameter integer CH_IN = 2,
    parameter integer CH_OUT = 3,
    parameter integer KERNEL_SIZE = 2,
    parameter integer STRIDE = 1,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [CH_IN*LENGTH*BITWIDTH-1:0] DATA_IN,
    output reg signed [CH_OUT*((LENGTH-KERNEL_SIZE)/STRIDE+1)*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID
);
    // --- Local parameters to set signals
    localparam integer L_OUT = (LENGTH - KERNEL_SIZE) / STRIDE + 1;
    localparam integer SIZE_WINDOW = CH_IN * KERNEL_SIZE;
    localparam integer SIZE_OUTPUT = CH_OUT * L_OUT;
    localparam integer NUM_GROUPS = SIZE_WINDOW / NUM_MULT;
    localparam integer FIRST_POS = LENGTH - KERNEL_SIZE - (L_OUT - 1) * STRIDE;
    localparam integer LAST_POS = LENGTH - KERNEL_SIZE;
    localparam integer BITS_ADR = (CH_IN * LENGTH > 1) ? $clog2(CH_IN * LENGTH) : 1;
    localparam integer BITS_GROUP = (NUM_GROUPS > 1) ? $clog2(NUM_GROUPS) : 1;
    localparam integer BITS_WEIGHT = (CH_OUT * NUM_GROUPS > 1) ? $clog2(CH_OUT * NUM_GROUPS) : 1;
    localparam integer BITS_NEURON = (CH_OUT > 1) ? $clog2(CH_OUT) : 1;
    localparam integer BITS_KERNEL = (KERNEL_SIZE > 1) ? $clog2(KERNEL_SIZE) : 1;

    // --- Accumulator oversizing, has to fit to BIAS and WEIGHTS
    localparam integer BITS_OVERSIZE = $clog2(SIZE_WINDOW + 1);

    // --- Parameter ordering = BIAS: {n-1, ..., 0}, Weights: {w_(n-1), ... w_0}
    localparam signed [CH_OUT*BITWIDTH-1:0] BIAS = { 8'sd3, 8'sd2, 8'sd1 };
    localparam signed [CH_OUT*SIZE_WINDOW*BITWIDTH-1:0] WEIGHTS = { -8'sd12, 8'sd11, -8'sd10, 8'sd9, -8'sd8, 8'sd7, -8'sd6, 8'sd5, -8'sd4, 8'sd3, -8'sd2, 8'sd1 };

    // --- Internal signals
    reg calc_delay, calc_start;
    wire rdy_own, start_ok;
    reg busy, flush, is_aborted;
    reg is_first_group, is_last_group, sample_mac;
    reg [BITS_GROUP-1:0] cnt_group;
    reg [BITS_ADR-1:0] position;
    reg [BITS_WEIGHT-1:0] cnt_weight;
    reg [BITS_NEURON-1:0] cnt_neuron, idx_bias;
    wire do_operation, last_group, last_position, last_neuron;
    wire stream, step_group, step_position;
    wire [NUM_MULT*BITWIDTH-1:0] mac_data, mac_weights;
    wire [BITWIDTH-1:0] mac_bias, mac_dout;
    wire [SIZE_OUTPUT*BITWIDTH-1:0] data_out_next;

    assign do_operation = EN && busy;
    assign last_group = (cnt_group == NUM_GROUPS - 1);
    assign last_position = (position == LAST_POS);
    assign last_neuron = (cnt_neuron == CH_OUT - 1);
    assign rdy_own = !busy && !sample_mac;
    assign DATA_VALID = EN && rdy_own && !is_aborted;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign mac_bias = BIAS[idx_bias*BITWIDTH +: BITWIDTH];
    assign mac_weights = WEIGHTS[cnt_weight*NUM_MULT*BITWIDTH +: NUM_MULT*BITWIDTH];

    // --- Each multiplier reads its value of the window directly from DATA_IN
    assign stream = do_operation && !flush;
    assign step_group = stream && !last_group;
    assign step_position = stream && last_group && !last_position;

    genvar lane;
    generate
        for (lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            localparam integer OFFSET_START = (lane / KERNEL_SIZE) * LENGTH + (lane % KERNEL_SIZE);
            localparam integer KERNEL_START = lane % KERNEL_SIZE;
            localparam integer KERNEL_STEP = NUM_MULT % KERNEL_SIZE;
            localparam integer ADR_STEP = (NUM_MULT / KERNEL_SIZE) * LENGTH + KERNEL_STEP;
            localparam integer ADR_STEP_WRAP = ADR_STEP + LENGTH - KERNEL_SIZE;

            reg [BITS_ADR-1:0] address;
            reg [BITS_KERNEL-1:0] kernel_idx;
            wire [BITS_KERNEL:0] kernel_sum;
            wire kernel_wrap;

            assign kernel_sum = kernel_idx + KERNEL_STEP;
            assign kernel_wrap = (kernel_sum >= KERNEL_SIZE);
            assign mac_data[lane*BITWIDTH +: BITWIDTH] = DATA_IN[address*BITWIDTH +: BITWIDTH];

            always@(posedge CLK_SYS) begin
                if(~RSTN) begin
                    address <= FIRST_POS + OFFSET_START;
                    kernel_idx <= KERNEL_START;
                end else if(step_group) begin
                    address <= address + (kernel_wrap ? ADR_STEP_WRAP : ADR_STEP);
                    kernel_idx <= (kernel_wrap) ? kernel_sum - KERNEL_SIZE : kernel_sum;
                end else if(step_position) begin
                    address <= position + STRIDE + OFFSET_START;
                    kernel_idx <= KERNEL_START;
                end else begin
                    address <= FIRST_POS + OFFSET_START;
                    kernel_idx <= KERNEL_START;
                end
            end
        end
    endgenerate

    // --- Shifting the new result into the output (a single value has nothing to shift)
    generate
        if (SIZE_OUTPUT == 1) begin : g_single_output
            assign data_out_next = mac_dout;
        end else begin : g_shift_output
            assign data_out_next = {mac_dout, DATA_OUT[BITWIDTH+:(SIZE_OUTPUT-1)*BITWIDTH]};
        end
    endgenerate

    // --- Using one MAC core for all output values
    MAC_CORE#(
        .BITWIDTH(BITWIDTH),
        .NUM_MULT(NUM_MULT),
        .BITS_OVERSIZE(BITS_OVERSIZE),
        .BITS_SCALE_BIAS(BITS_SCALE_BIAS),
        .BITS_SCALE_DOUT(BITS_SCALE_DOUT)
    ) MAC_UNIT (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(do_operation),
        .DO_CLEAR(is_first_group),
        .DO_BIAS(1'b0),
        .IN_BIAS(mac_bias),
        .IN_WEIGHTS(mac_weights),
        .IN_DATA(mac_data),
        .OUT_DATA(mac_dout)
    );

    // --- Control Sequence
    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            calc_delay <= 1'd1;
            calc_start <= 1'd0;
            busy <= 1'd0;
            flush <= 1'd0;
            is_aborted <= 1'd1;
            is_first_group <= 1'd0;
            is_last_group <= 1'd0;
            sample_mac <= 1'd0;
            cnt_group <= 'd0;
            position <= FIRST_POS;
            cnt_weight <= 'd0;
            cnt_neuron <= 'd0;
            idx_bias <= 'd0;
            DATA_OUT <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;
            sample_mac <= do_operation && is_last_group;
            DATA_OUT <= (EN && sample_mac) ? data_out_next : DATA_OUT;

            if(do_operation && !flush) begin
                // --- State: Streaming one group of weights and data into the multipliers
                is_first_group <= (cnt_group == 'd0);
                is_last_group <= last_group;
                idx_bias <= cnt_neuron;
                if(!last_group) begin
                    cnt_group <= cnt_group + 'd1;
                    cnt_weight <= cnt_weight + 'd1;
                end else begin
                    cnt_group <= 'd0;
                    if(!last_position) begin
                        position <= position + STRIDE;
                        cnt_weight <= cnt_weight - (NUM_GROUPS - 1);
                    end else begin
                        position <= FIRST_POS;
                        cnt_weight <= cnt_weight + 'd1;
                        cnt_neuron <= cnt_neuron + 'd1;
                        flush <= last_neuron;
                    end
                end
            end else begin
                // --- State: Idle, last cycle of the pipeline or abort
                busy <= EN && !busy && calc_start;
                flush <= 1'd0;
                is_aborted <= (busy || sample_mac) ? !EN : (calc_start && !EN) || (is_aborted && !(EN && calc_start));
                is_first_group <= 1'd0;
                is_last_group <= 1'd0;
                cnt_group <= 'd0;
                position <= FIRST_POS;
                cnt_weight <= 'd0;
                cnt_neuron <= 'd0;
                idx_bias <= 'd0;
            end
        end
    end
endmodule
