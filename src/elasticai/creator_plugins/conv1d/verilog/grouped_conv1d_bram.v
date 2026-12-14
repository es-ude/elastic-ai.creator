//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     12.12.2026, 09:00:00
// Last Change:     12.12.2026, 12:10:00
// Copied on: 	    §{date_copy_created}
// Module Name:     1D grouped convolution layer with BRAM (only inference, no padding)
// Target Devices:  FPGA
// Tool Versions:   1v0
// Processing:      Same as GROUPED_CONV1D_ARRAY, cycles + 3 instead of + 2. Weights and bias in a dual port BRAM, the PARAM_* ports write them while idle.
// Dependencies:    MAC core, BRAM_DUAL, multipliers (DSP, LUT)
//
// State: 	        Not tested!
// Improvements:    None
//
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY).
//                  Input    = [CH_IN][LENGTH], channel by channel. Address a of ADR_IN is the element which is
//                             at bits [a*BITWIDTH +: BITWIDTH] of a vector with element 0 at the MSB
//                  DATA_OUT = [CH_OUT][(L_OUT - POOL_SIZE) / POOL_STEP + 1], channel by channel (POOL_MODE 0: L_OUT). The results are
//                             stored in a register array, ADR_OUT/DATA_OUT read the array by address (one word of NUM_RD results per cycle).
//
// Data ports:      ADR_IN          --> (out) NUM_MULT addresses of the input values, one per multiplier,
//                                      each $clog2(CH_IN * LENGTH + 1) bits wide
//                  DATA_IN         --> (in) NUM_MULT input values, the value of ADR_IN[k] in bits [k*BITWIDTH +: BITWIDTH],
//                                      combinational read, valid in the cycle of the address
//                  ADR_OUT         --> (in) NUM_RD addresses of results, each $clog2(results + 1) bits
//                  DATA_OUT        --> (out) NUM_RD results of the addresses, combinational read, valid with DATA_VALID. With
//                                      NUM_RD = results and ADR_OUT[k] = k it is the vector of all results (first result in bits [0 +: BITWIDTH])
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  LENGTH          --> Number of input values per input channel
//                  CH_IN           --> Number of input channels (all groups)
//                  CH_OUT          --> Number of output channels (all groups)
//                  GROUPS          --> Number of groups, CH_IN and CH_OUT have to be divisible by it. Output channel o
//                                      of group g = o / (CH_OUT / GROUPS) only uses the input channels of the same group
//                                      (as groups of torch.nn.Conv1d). GROUPS = 1: normal convolution, GROUPS = CH_IN:
//                                      depthwise convolution
//                  KERNEL_SIZE     --> Length of the filter kernel
//                  STRIDE          --> Step between two window positions
//                  NUM_MULT        --> Number of multiplier units used in the MAC,
//                                      (CH_IN / GROUPS) * KERNEL_SIZE has to be divisible by it
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//                  POOL_MODE       --> 0: no pooling, 1: maximum, 2: average (floor) over POOL_SIZE results
//                  POOL_SIZE       --> Size of the pooling window (power of two for the average).
//                  POOL_STEP       --> Step between two pooling windows (any value >= 1, equal to POOL_SIZE: no overlap,
//                                      smaller: overlapping windows, larger: gaps between the windows).
//                                      The results of one output channel are pooled while they are computed, the
//                                      first (L_OUT - POOL_SIZE) % POOL_STEP results do not start a window and are ignored,
//                                      as in MaxPooling1d/AvgPooling1d. The layer then provides CH_OUT * ((L_OUT - POOL_SIZE) / POOL_STEP + 1) results.
//                  NUM_RD          --> Number of results which are read per cycle with ADR_OUT (= NUM_MULT of the layer behind, or the number of all results to get them as one vector)
//                  BRAM_PATH       --> File with the content of the BRAM (if "" not initialized)
// Localparams:     BITS_OVERSIZE   --> Bits for oversizing the accumulator of the MAC, depends on the
//                                      weights and bias (default: worst case)
// Memory content:  One word has NUM_MULT * BITWIDTH bits, multiplier k uses bits [k*BITWIDTH +: BITWIDTH].
//                  Address 0 ... CH_OUT * NUM_CHUNKS - 1: weights in the order [CH_OUT][CH_IN / GROUPS][KERNEL_SIZE],
//                  NUM_MULT consecutive weights per word, NUM_CHUNKS = (CH_IN / GROUPS) * KERNEL_SIZE / NUM_MULT
//                  Address CH_OUT * NUM_CHUNKS + j: bias of output channel j (lowest BITWIDTH bits)
//                  As in CONV1D_ARRAY the order is backwards (the last value of the software layer comes first):
//                  the input has its first element at the MSB (address a of ADR_IN = bits [a*BITWIDTH +: BITWIDTH]), the results are read as in CONV1D_ARRAY, the first computed channel is the last one.
//////////////////////////////////////////////////////////////////////////////////


module GROUPED_CONV1D_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer LENGTH = 6,
    parameter integer CH_IN = 4,
    parameter integer CH_OUT = 4,
    parameter integer GROUPS = 2,
    parameter integer KERNEL_SIZE = 2,
    parameter integer STRIDE = 1,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0,
    parameter integer POOL_MODE = 0,
    parameter integer POOL_SIZE = 1,
    parameter integer POOL_STEP = 1,
    parameter integer NUM_RD = 1,
    parameter BRAM_PATH = ""
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [NUM_MULT*$clog2(CH_IN*LENGTH + 1)-1:0] ADR_IN,
    input wire signed [NUM_MULT*BITWIDTH-1:0] DATA_IN,
    input wire [NUM_RD*$clog2(CH_OUT*((((LENGTH-KERNEL_SIZE)/STRIDE+1) - ((POOL_MODE == 0) ? 1 : POOL_SIZE))/((POOL_MODE == 0) ? 1 : POOL_STEP) + 1) + 1)-1:0] ADR_OUT,
    output wire signed [NUM_RD*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [(((CH_OUT * ((CH_IN / GROUPS) * KERNEL_SIZE / NUM_MULT + 1)) > 1) ? $clog2(CH_OUT * ((CH_IN / GROUPS) * KERNEL_SIZE / NUM_MULT + 1)) : 1)-1:0] PARAM_ADR,
    input wire [NUM_MULT*BITWIDTH-1:0] PARAM_DIN
);
    localparam integer L_OUT = (LENGTH - KERNEL_SIZE) / STRIDE + 1;
    localparam integer CH_IN_GROUP = CH_IN / GROUPS;
    localparam integer CH_OUT_GROUP = CH_OUT / GROUPS;
    localparam integer SIZE_WINDOW = CH_IN_GROUP * KERNEL_SIZE;
    localparam integer POOL_WINDOW = (POOL_MODE == 0) ? 1 : POOL_SIZE;
    localparam integer POOL_PHASES = (POOL_MODE == 0) ? 1 : POOL_STEP;
    localparam integer NUM_POOLED = (L_OUT - POOL_WINDOW) / POOL_PHASES + 1;
    localparam integer POOL_SKIP = (L_OUT - POOL_WINDOW) % POOL_PHASES;
    localparam integer NUM_SLOTS = (POOL_WINDOW + POOL_PHASES - 1) / POOL_PHASES;
    localparam integer BITS_PHASE = (POOL_PHASES > 1) ? $clog2(POOL_PHASES) : 1;
    localparam integer BITS_SLOT = (NUM_SLOTS > 1) ? $clog2(NUM_SLOTS) : 1;
    localparam integer SIZE_RESULT = CH_OUT * NUM_POOLED;
    localparam integer POOL_SHIFT = (POOL_WINDOW > 1) ? $clog2(POOL_WINDOW) : 0;
    localparam integer ACC_WIDTH = (POOL_MODE == 2) ? BITWIDTH + POOL_SHIFT : BITWIDTH;
    localparam integer BITS_RES = (L_OUT > 1) ? $clog2(L_OUT) : 1;
    localparam integer BITS_POOL = (POOL_WINDOW > 1) ? $clog2(POOL_WINDOW) : 1;
    localparam integer BITS_WR = (SIZE_RESULT > 1) ? $clog2(SIZE_RESULT) : 1;
    localparam integer BITS_ADR_PORT = $clog2(CH_IN * LENGTH + 1);
    localparam integer BITS_RD_PORT = $clog2(SIZE_RESULT + 1);
    localparam integer NUM_CHUNKS = SIZE_WINDOW / NUM_MULT;
    localparam integer FIRST_POS = LENGTH - KERNEL_SIZE - (L_OUT - 1) * STRIDE;
    localparam integer GROUP_SPAN = CH_IN_GROUP * LENGTH;
    localparam integer BACK_STEP = (L_OUT - 1) * STRIDE;
    localparam integer BITS_ADR = (CH_IN * LENGTH > 1) ? $clog2(CH_IN * LENGTH) : 1;
    localparam integer BITS_CHUNK = (NUM_CHUNKS > 1) ? $clog2(NUM_CHUNKS) : 1;
    localparam integer BITS_WEIGHT = (CH_OUT * NUM_CHUNKS > 1) ? $clog2(CH_OUT * NUM_CHUNKS) : 1;
    localparam integer BITS_NEURON = (CH_OUT > 1) ? $clog2(CH_OUT) : 1;
    localparam integer BITS_IN_GROUP = (CH_OUT_GROUP > 1) ? $clog2(CH_OUT_GROUP) : 1;
    localparam integer BITS_KERNEL = (KERNEL_SIZE > 1) ? $clog2(KERNEL_SIZE) : 1;

    localparam integer BIAS_BASE = CH_OUT * NUM_CHUNKS;
    localparam integer RAM_DEPTH = BIAS_BASE + CH_OUT;
    localparam integer ADR_WIDTH = (RAM_DEPTH > 1) ? $clog2(RAM_DEPTH) : 1;

    localparam integer BITS_OVERSIZE = $clog2(SIZE_WINDOW + 1);

    reg calc_delay, calc_start;
    wire rdy_own, start_ok;
    reg busy, flush, is_aborted;
    reg is_first_chunk, is_last_chunk, sample_pre, sample_mac;
    reg calc_q, clear_q;
    reg [NUM_MULT*BITWIDTH-1:0] data_q;
    reg [BITS_CHUNK-1:0] cnt_chunk;
    reg [BITS_ADR-1:0] position;
    reg [BITS_RES-1:0] cnt_pos;
    reg [BITS_WEIGHT-1:0] cnt_weight;
    reg [BITS_NEURON-1:0] cnt_neuron, idx_bias;
    wire do_operation, streaming, last_chunk, last_position, last_neuron;
    wire step_chunk, step_window;
    wire [BITS_ADR-1:0] ns_next, win_next;
    wire [NUM_MULT*BITWIDTH-1:0] mac_data, mac_weights;
    wire [BITWIDTH-1:0] mac_bias, mac_dout;
    wire [BITWIDTH-1:0] result_value;
    reg signed [BITWIDTH-1:0] result [0:SIZE_RESULT-1];
    reg [BITS_WR-1:0] wr_idx;
    wire write_result;

    reg [BITS_WEIGHT-1:0] weight_next;
    wire write_params;
    wire [ADR_WIDTH-1:0] adr_a, adr_b;
    wire [NUM_MULT*BITWIDTH-1:0] bram_dout_a, bram_dout_b;

    assign do_operation = EN && busy;
    assign streaming = do_operation && !flush;
    assign last_chunk = (cnt_chunk == NUM_CHUNKS - 1);
    assign last_position = (cnt_pos == L_OUT - 1);
    assign last_neuron = (cnt_neuron == CH_OUT - 1);
    assign rdy_own = !busy && !sample_pre && !sample_mac;
    assign DATA_VALID = EN && rdy_own && !is_aborted;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign write_params = rdy_own && !(EN && calc_start) && PARAM_WE;

    always@(*) begin
        if(!streaming) begin
            weight_next = 'd0;
        end else if(!last_chunk) begin
            weight_next = cnt_weight + 'd1;
        end else if(!last_position) begin
            weight_next = cnt_weight - (NUM_CHUNKS - 1);
        end else begin
            weight_next = cnt_weight + 'd1;
        end
    end

    assign adr_a = cnt_weight;
    assign adr_b = write_params ? PARAM_ADR : (BIAS_BASE + idx_bias);
    assign mac_weights = bram_dout_a;
    assign mac_bias = bram_dout_b[BITWIDTH-1:0];

    BRAM_DUAL#(
        .BITWIDTH(NUM_MULT*BITWIDTH),
        .RAMWIDTH(RAM_DEPTH),
        .DATAFILE(BRAM_PATH)
    ) PARAM_MEM (
        .CLK_RAM(CLK_SYS),
        .EN(EN || write_params),
        .WE_A(1'b0),
        .WE_B(write_params),
        .ADR_A(adr_a),
        .ADR_B(adr_b),
        .DIN_A({NUM_MULT*BITWIDTH{1'b0}}),
        .DIN_B(PARAM_DIN),
        .DOUT_A(bram_dout_a),
        .DOUT_B(bram_dout_b)
    );

    assign step_chunk = streaming && !last_chunk;
    assign step_window = streaming && last_chunk;
    assign win_next = last_position ? ns_next : position + STRIDE;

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
            assign ADR_IN[lane*BITS_ADR_PORT +: BITS_ADR_PORT] = address;
            assign mac_data[lane*BITWIDTH +: BITWIDTH] = DATA_IN[lane*BITWIDTH +: BITWIDTH];

            always@(posedge CLK_SYS) begin
                if(~RSTN) begin
                    address <= FIRST_POS + OFFSET_START;
                    kernel_idx <= KERNEL_START;
                end else if(step_chunk) begin
                    address <= address + (kernel_wrap ? ADR_STEP_WRAP : ADR_STEP);
                    kernel_idx <= (kernel_wrap) ? kernel_sum - KERNEL_SIZE : kernel_sum;
                end else if(step_window) begin
                    address <= win_next + OFFSET_START;
                    kernel_idx <= KERNEL_START;
                end else begin
                    address <= FIRST_POS + OFFSET_START;
                    kernel_idx <= KERNEL_START;
                end
            end
        end
    endgenerate

    // --- Start of the window of the next output channel: all output channels of a group read the same
    //     CH_IN_GROUP input channels. The groups follow each other, so the start moves by GROUP_SPAN
    //     addresses after CH_OUT_GROUP output channels. It follows from the last position of the
    //     channel which ends (BACK_STEP positions behind the start), so no start register is needed.
    //     With one group it is the constant FIRST_POS.
    generate
        if (GROUPS == 1) begin : g_single
            assign ns_next = FIRST_POS;
        end else begin : g_multi
            reg [BITS_IN_GROUP-1:0] cnt_in_group;
            wire last_in_group;

            assign last_in_group = (cnt_in_group == CH_OUT_GROUP - 1);
            assign ns_next = last_neuron ? FIRST_POS : (last_in_group ? position + (GROUP_SPAN - BACK_STEP) : position - BACK_STEP);

            always@(posedge CLK_SYS) begin
                if(~RSTN || !streaming) begin
                    cnt_in_group <= 'd0;
                end else if(last_chunk && last_position) begin
                    cnt_in_group <= (last_in_group) ? 'd0 : cnt_in_group + 'd1;
                end
            end
        end
    endgenerate

    // --- Pooling of the results: POOL_MODE 0 none, 1 maximum, 2 average of the POOL_SIZE results of a window.
    //     The windows start POOL_STEP results apart. If they overlap, up to NUM_SLOTS windows are open at the
    //     same time, each in one slot (accumulator, position in the window). A new window uses the slots in turn.
    generate
        if (POOL_MODE == 0) begin : g_no_pool
            assign write_result = sample_mac;
            assign result_value = mac_dout;
        end else begin : g_pool
            reg [BITS_RES-1:0] res_pos;
            reg [BITS_PHASE-1:0] phase;
            reg [BITS_SLOT-1:0] next_slot;
            wire res_take, new_window, channel_end;
            wire signed [ACC_WIDTH-1:0] value;
            wire [NUM_SLOTS-1:0] slot_end;
            wire [BITWIDTH-1:0] merged [0:NUM_SLOTS];

            assign res_take = EN && sample_mac && (res_pos >= POOL_SKIP);
            assign new_window = (phase == 0);
            assign channel_end = EN && sample_mac && (res_pos == L_OUT - 1);
            assign value = $signed(mac_dout);
            assign merged[0] = 'd0;
            assign write_result = |slot_end;
            assign result_value = merged[NUM_SLOTS];

            genvar slot;
            for (slot = 0; slot < NUM_SLOTS; slot = slot + 1) begin : g_slot
                reg active;
                reg [BITS_POOL-1:0] offset;
                reg signed [ACC_WIDTH-1:0] acc;
                wire starts, takes, is_end;
                wire [BITS_POOL-1:0] offset_now;
                wire signed [ACC_WIDTH-1:0] acc_next;
                wire [BITWIDTH-1:0] pooled;

                assign starts = new_window && (next_slot == slot);
                assign takes = res_take && (active || starts);
                assign offset_now = starts ? 'd0 : offset;
                assign is_end = takes && (offset_now == POOL_WINDOW - 1);
                assign acc_next = starts ? value :
                                  ((POOL_MODE == 1) ? ((value > acc) ? value : acc) : (acc + value));
                assign pooled = (POOL_MODE == 2) ? (acc_next >>> POOL_SHIFT) : acc_next;
                assign slot_end[slot] = is_end;
                assign merged[slot + 1] = merged[slot] | (is_end ? pooled : 'd0);

                always@(posedge CLK_SYS) begin
                    if(~RSTN || calc_start || channel_end) begin
                        active <= 1'b0;
                        offset <= 'd0;
                        acc <= 'sd0;
                    end else if(takes) begin
                        active <= !is_end;
                        offset <= offset_now + 'd1;
                        acc <= acc_next;
                    end
                end
            end

            // The results of one output channel come one after the other, the first POOL_SKIP
            // of them do not start a window which is completed and are ignored
            always@(posedge CLK_SYS) begin
                if(~RSTN || calc_start || channel_end) begin
                    res_pos <= 'd0;
                    phase <= 'd0;
                    next_slot <= 'd0;
                end else if(EN && sample_mac) begin
                    res_pos <= res_pos + 'd1;
                    if(res_take) begin
                        phase <= (phase == POOL_PHASES - 1) ? 'd0 : phase + 'd1;
                        if(new_window) begin
                            next_slot <= (next_slot == NUM_SLOTS - 1) ? 'd0 : next_slot + 'd1;
                        end
                    end
                end
            end
        end
    endgenerate

    // --- Results: one register per value, written in the order of computation (the first result is
    //     element 0 is the result at address 0). ADR_OUT reads them
    integer idx_init;
    initial begin
        for (idx_init = 0; idx_init < SIZE_RESULT; idx_init = idx_init + 1) begin
            result[idx_init] = 'sd0;
        end
    end

    always@(posedge CLK_SYS) begin
        if(~RSTN || calc_start) begin
            wr_idx <= 'd0;
        end else if(EN && write_result) begin
            result[wr_idx] <= result_value;
            wr_idx <= (wr_idx == SIZE_RESULT - 1) ? 'd0 : wr_idx + 'd1;
        end
    end

    genvar rd;
    generate
        for (rd = 0; rd < NUM_RD; rd = rd + 1) begin : g_rd
            assign DATA_OUT[rd*BITWIDTH +: BITWIDTH] = result[ADR_OUT[rd*BITS_RD_PORT +: BITS_RD_PORT]];
        end
    endgenerate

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
        .DO_CALC(calc_q),
        .DO_CLEAR(clear_q),
        .DO_BIAS(1'b0),
        .IN_BIAS(mac_bias),
        .IN_WEIGHTS(mac_weights),
        .IN_DATA(data_q),
        .OUT_DATA(mac_dout)
    );

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            calc_delay <= 1'd1;
            calc_start <= 1'd0;
            busy <= 1'd0;
            flush <= 1'd0;
            is_aborted <= 1'd1;
            is_first_chunk <= 1'd0;
            is_last_chunk <= 1'd0;
            sample_pre <= 1'd0;
            sample_mac <= 1'd0;
            calc_q <= 1'd0;
            clear_q <= 1'd0;
            data_q <= 'd0;
            cnt_chunk <= 'd0;
            position <= FIRST_POS;
            cnt_pos <= 'd0;
            cnt_weight <= 'd0;
            cnt_neuron <= 'd0;
            idx_bias <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;
            sample_pre <= do_operation && is_last_chunk;
            sample_mac <= sample_pre;
            calc_q <= do_operation;
            clear_q <= is_first_chunk;
            data_q <= mac_data;
            cnt_weight <= weight_next;

            if(streaming) begin
                is_first_chunk <= (cnt_chunk == 'd0);
                is_last_chunk <= last_chunk;
                idx_bias <= cnt_neuron;
                if(!last_chunk) begin
                    cnt_chunk <= cnt_chunk + 'd1;
                end else begin
                    cnt_chunk <= 'd0;
                    position <= win_next;
                    if(!last_position) begin
                        cnt_pos <= cnt_pos + 'd1;
                    end else begin
                        cnt_pos <= 'd0;
                        cnt_neuron <= cnt_neuron + 'd1;
                        flush <= last_neuron;
                    end
                end
            end else begin
                busy <= EN && !busy && calc_start;
                flush <= 1'd0;
                is_aborted <= (busy || sample_pre || sample_mac) ? !EN : (calc_start && !EN) || (is_aborted && !(EN && calc_start));
                is_first_chunk <= 1'd0;
                is_last_chunk <= 1'd0;
                cnt_chunk <= 'd0;
                position <= FIRST_POS;
                cnt_pos <= 'd0;
                cnt_neuron <= 'd0;
                idx_bias <= 'd0;
            end
        end
    end
endmodule
