//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     06.12.2026, 10:00:00
// Last Change:     07.12.2026, 08:45:00
// Copied on: 	    §{date_copy_created}
// Module Name:     1D convolution layer with BRAM (only inference, no padding)
// Target Devices:  FPGA
// Tool Versions:   1v2
// Processing:      Same interface and data ordering as CONV1D_ARRAY. Weights and bias
//                  are not constants but are stored in one dual port BRAM: port A streams
//                  one word with the weights of all NUM_MULT multipliers per cycle, port B
//                  reads the bias of the current output channel. The read address of each
//                  multiplier is a register that is advanced by constant steps. The values selected from DATA_IN
//                  are registered in front of the MAC, so the long path through the address
//                  calculation and the input multiplexer ends in this register. The BRAM output
//                  register delays the weights and the bias by the same cycle, the control signals of
//                  the MAC are delayed as well. A run takes one cycle more than in CONV1D_ARRAY:
//                  CH_OUT * L_OUT * CH_IN * KERNEL_SIZE / NUM_MULT + 3.
//                  While idle port B is used from outside to overwrite weights and bias: while
//                  MOD_RDY is high and no run is starting, PARAM_DIN is written to the address
//                  PARAM_ADR with PARAM_WE on each posedge (also with EN low). Writes during
//                  a calculation are ignored. Tie PARAM_WE to zero if unused.
// Dependencies:    MAC core, BRAM_DUAL, multipliers (DSP, LUT)
//
// State: 	        Not tested!
// Improvements:    None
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
//                  BRAM_PATH       --> File with the content of the BRAM (if "" not initialized)
// Localparams:     BITS_OVERSIZE   --> Bits for oversizing the accumulator of the MAC, depends on the
//                                      weights and bias (default: worst case)
// Memory content:  One word has NUM_MULT * BITWIDTH bits, multiplier k uses bits [k*BITWIDTH +: BITWIDTH].
//                  Address 0 ... CH_OUT * NUM_GROUPS - 1: weights in the order [CH_OUT][CH_IN][KERNEL_SIZE],
//                  NUM_MULT consecutive weights per word, NUM_GROUPS = CH_IN * KERNEL_SIZE / NUM_MULT
//                  Address CH_OUT * NUM_GROUPS + j: bias of output channel j (lowest BITWIDTH bits)
//                  As in CONV1D_ARRAY the order is backwards (the last value of the software layer comes first):
//                  DATA_IN has its first element at the MSB, the first computed channel is the last one.
//////////////////////////////////////////////////////////////////////////////////


module CONV1D_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer LENGTH = 6,
    parameter integer CH_IN = 2,
    parameter integer CH_OUT = 3,
    parameter integer KERNEL_SIZE = 2,
    parameter integer STRIDE = 1,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0,
    parameter BRAM_PATH = ""
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [CH_IN*LENGTH*BITWIDTH-1:0] DATA_IN,
    output reg signed [CH_OUT*((LENGTH-KERNEL_SIZE)/STRIDE+1)*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [(((CH_OUT * (CH_IN * KERNEL_SIZE / NUM_MULT + 1)) > 1) ? $clog2(CH_OUT * (CH_IN * KERNEL_SIZE / NUM_MULT + 1)) : 1)-1:0] PARAM_ADR,
    input wire [NUM_MULT*BITWIDTH-1:0] PARAM_DIN
);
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

    localparam integer BIAS_BASE = CH_OUT * NUM_GROUPS;
    localparam integer RAM_DEPTH = BIAS_BASE + CH_OUT;
    localparam integer ADR_WIDTH = (RAM_DEPTH > 1) ? $clog2(RAM_DEPTH) : 1;

    localparam integer BITS_OVERSIZE = $clog2(SIZE_WINDOW + 1);

    reg calc_delay, calc_start;
    wire rdy_own, start_ok;
    reg busy, flush, is_aborted;
    reg is_first_group, is_last_group, sample_pre, sample_mac;
    reg calc_q, clear_q;
    reg [NUM_MULT*BITWIDTH-1:0] data_q;
    reg [BITS_GROUP-1:0] cnt_group;
    reg [BITS_ADR-1:0] position;
    reg [BITS_WEIGHT-1:0] cnt_weight;
    reg [BITS_NEURON-1:0] cnt_neuron, idx_bias;
    wire do_operation, streaming, last_group, last_position, last_neuron;
    wire step_group, step_position;
    wire [NUM_MULT*BITWIDTH-1:0] mac_data, mac_weights;
    wire [BITWIDTH-1:0] mac_bias, mac_dout;
    wire [SIZE_OUTPUT*BITWIDTH-1:0] data_out_next;

    reg [BITS_WEIGHT-1:0] weight_next;
    wire write_params;
    wire [ADR_WIDTH-1:0] adr_a, adr_b;
    wire [NUM_MULT*BITWIDTH-1:0] bram_dout_a, bram_dout_b;

    assign do_operation = EN && busy;
    assign streaming = do_operation && !flush;
    assign last_group = (cnt_group == NUM_GROUPS - 1);
    assign last_position = (position == LAST_POS);
    assign last_neuron = (cnt_neuron == CH_OUT - 1);
    assign rdy_own = !busy && !sample_pre && !sample_mac;
    assign DATA_VALID = EN && rdy_own && !is_aborted;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign write_params = rdy_own && !(EN && calc_start) && PARAM_WE;

    always@(*) begin
        if(!streaming) begin
            weight_next = 'd0;
        end else if(!last_group) begin
            weight_next = cnt_weight + 'd1;
        end else if(!last_position) begin
            weight_next = cnt_weight - (NUM_GROUPS - 1);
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

    assign step_group = streaming && !last_group;
    assign step_position = streaming && last_group && !last_position;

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

    generate
        if (SIZE_OUTPUT == 1) begin : g_single_output
            assign data_out_next = mac_dout;
        end else begin : g_shift_output
            assign data_out_next = {mac_dout, DATA_OUT[BITWIDTH+:(SIZE_OUTPUT-1)*BITWIDTH]};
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
            is_first_group <= 1'd0;
            is_last_group <= 1'd0;
            sample_pre <= 1'd0;
            sample_mac <= 1'd0;
            calc_q <= 1'd0;
            clear_q <= 1'd0;
            data_q <= 'd0;
            cnt_group <= 'd0;
            position <= FIRST_POS;
            cnt_weight <= 'd0;
            cnt_neuron <= 'd0;
            idx_bias <= 'd0;
            DATA_OUT <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;
            sample_pre <= do_operation && is_last_group;
            sample_mac <= sample_pre;
            calc_q <= do_operation;
            clear_q <= is_first_group;
            data_q <= mac_data;
            DATA_OUT <= (EN && sample_mac) ? data_out_next : DATA_OUT;
            cnt_weight <= weight_next;

            if(streaming) begin
                is_first_group <= (cnt_group == 'd0);
                is_last_group <= last_group;
                idx_bias <= cnt_neuron;
                if(!last_group) begin
                    cnt_group <= cnt_group + 'd1;
                end else begin
                    cnt_group <= 'd0;
                    if(!last_position) begin
                        position <= position + STRIDE;
                    end else begin
                        position <= FIRST_POS;
                        cnt_neuron <= cnt_neuron + 'd1;
                        flush <= last_neuron;
                    end
                end
            end else begin
                busy <= EN && !busy && calc_start;
                flush <= 1'd0;
                is_aborted <= (busy || sample_pre || sample_mac) ? !EN : (calc_start && !EN) || (is_aborted && !(EN && calc_start));
                is_first_group <= 1'd0;
                is_last_group <= 1'd0;
                cnt_group <= 'd0;
                position <= FIRST_POS;
                cnt_neuron <= 'd0;
                idx_bias <= 'd0;
            end
        end
    end
endmodule
