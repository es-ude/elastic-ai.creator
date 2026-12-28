//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     21.10.2026, 17:23:01
// Last Change:     12.12.2026, 17:20:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Template of a BRAM-used linear / fully connected layer (only inference)
// Target Devices:  FPGA
// Tool Versions:   2v1
// Processing:      Same as LINEAR_ARRAY (cycles SIZE_OUTPUT * SIZE_INPUT / NUM_MULT + 2). Weights and bias in a dual port BRAM, the PARAM_* ports write them while idle.
// Dependencies:    MAC core, BRAM_DUAL, multipliers (DSP, LUT)
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    Actual rounding error at output, coming from downscaling? Add
// Data ports:      ADR_IN          --> (out) NUM_MULT addresses of the input values (one per multiplier, value
//                                      cnt_group * NUM_MULT + k), each $clog2(SIZE_INPUT + 1) bits wide
//                  DATA_IN         --> (in) NUM_MULT input values, the value of ADR_IN[k] in bits [k*BITWIDTH +: BITWIDTH],
//                                      combinational read, valid in the cycle of the address
//                  ADR_OUT         --> (in) NUM_RD addresses of results, each $clog2(SIZE_OUTPUT + 1) bits
//                  DATA_OUT        --> (out) NUM_RD results of the addresses, combinational read, valid with DATA_VALID. With
//                                      NUM_RD = SIZE_OUTPUT and ADR_OUT[k] = k it is the vector of all results, neuron j is
//                                      DATA_OUT[j * BITWIDTH +: BITWIDTH]
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  SIZE_INPUT      --> Number of input values (divisible by NUM_MULT)
//                  SIZE_OUTPUT     --> Number of output values (=number of neurons)
//                  NUM_MULT        --> Number of multiplier units used in the MAC
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//                  NUM_RD          --> Number of results which are read per cycle with ADR_OUT (= NUM_MULT of the layer behind, or the number of all results to get them as one vector)
//                  BRAM_PATH       --> File with the content of the BRAM (if "" not initialized). A relative
//                                      path counts from the working directory of the tool
// Memory content:  One word has NUM_MULT * BITWIDTH bits, multiplier k uses bits [k*BITWIDTH +: BITWIDTH].
//                  NUM_WORDS = SIZE_OUTPUT * SIZE_INPUT / NUM_MULT
//                  Address 0 ... NUM_WORDS - 1:  weights of all neurons one after the other, NUM_MULT
//                                                consecutive weights per word
//                  Address NUM_WORDS:            zero word (taken over by the last cycle of a run)
//                  Address NUM_WORDS + 1 + j:    bias (lowest BITWIDTH bits)
//                  Input i is the value at address i of ADR_IN/DATA_IN, neuron j is the result at address j of ADR_OUT/DATA_OUT.
//                  As the data of the first list element is at the MSB, the memory is filled backwards:
//                  the weight of the last input of the last neuron is at address 0, the first computed
//                  neuron is the last one, its bias is the first one behind the zero word.
//////////////////////////////////////////////////////////////////////////////////


module LINEAR_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer SIZE_INPUT = 4,
    parameter integer SIZE_OUTPUT = 3,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0,
    parameter integer NUM_RD = 1,
    parameter BRAM_PATH = ""
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [NUM_MULT*$clog2(SIZE_INPUT + 1)-1:0] ADR_IN,
    input wire signed [NUM_MULT*BITWIDTH-1:0] DATA_IN,
    input wire [NUM_RD*$clog2(SIZE_OUTPUT + 1)-1:0] ADR_OUT,
    output wire signed [NUM_RD*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [$clog2(SIZE_OUTPUT * SIZE_INPUT / NUM_MULT + 1 + SIZE_OUTPUT)-1:0] PARAM_ADR,
    input wire [NUM_MULT*BITWIDTH-1:0] PARAM_DIN
);
    localparam integer STOP_NEURON_CNT = SIZE_INPUT / NUM_MULT - 1;
    localparam integer BITS_OVERSIZE = $clog2(SIZE_INPUT + 1);
    localparam integer BITS_WR = (SIZE_OUTPUT > 1) ? $clog2(SIZE_OUTPUT) : 1;
    localparam integer BITS_ADR_PORT = $clog2(SIZE_INPUT + 1);
    localparam integer BITS_RD_PORT = $clog2(SIZE_OUTPUT + 1);

    localparam integer NUM_WEIGHTS = SIZE_INPUT * SIZE_OUTPUT;
    localparam integer NUM_GROUPS = SIZE_INPUT / NUM_MULT;
    localparam integer NUM_WORDS = NUM_WEIGHTS / NUM_MULT;
    localparam integer BIAS_BASE = NUM_WORDS + 1;
    localparam integer RAM_DEPTH = BIAS_BASE + SIZE_OUTPUT;
    localparam integer ADR_WIDTH = $clog2(RAM_DEPTH);

    wire [BITWIDTH-1:0] mac_dout;
    wire mac_done, mac_busy, calc_trigger_ops, calc_init, clear_ops, do_clear;
    reg active_process, do_calc_dly, is_aborted;
    reg calc_delay, calc_start, calc_start_dly, sample_mac, start_dropped;
    wire rdy_own, start_ok;
    reg [$clog2(STOP_NEURON_CNT):0] cnt_ite;
    reg [$clog2(SIZE_OUTPUT):0] cnt_idx, idx_next;
    reg signed [BITWIDTH-1:0] result [0:SIZE_OUTPUT-1];
    reg [BITS_WR-1:0] wr_idx;
    wire [NUM_MULT * BITWIDTH-1:0] bram_dout_a, bram_dout_b, data_group;
    wire [BITWIDTH-1:0] bias;
    reg [$clog2(NUM_GROUPS + 1)-1:0] cnt_group;
    reg [$clog2(NUM_WORDS + 1)-1:0] cnt_word, word_next;
    wire write_params;
    wire [ADR_WIDTH-1:0] adr_a, adr_b, bias_adr;

    assign clear_ops = ~(|cnt_ite || !mac_busy);
    assign mac_busy = active_process;
    assign mac_done = EN && !active_process && !is_aborted;
    assign do_clear = (active_process && cnt_word == 'd0) || clear_ops;
    assign calc_trigger_ops = EN && calc_start;
    assign calc_init = calc_start || calc_start_dly;
    assign DATA_VALID = mac_done && !start_dropped && cnt_idx != SIZE_OUTPUT;
    assign rdy_own = !mac_busy && cnt_idx != SIZE_OUTPUT;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign write_params = rdy_own && !calc_trigger_ops && PARAM_WE;

    always@(*) begin
        if(EN && mac_busy) begin
            word_next = cnt_word + 'd1;
        end else begin
            word_next = 'd0;
        end
        if(calc_trigger_ops || mac_busy) begin
            if(NUM_MULT == SIZE_INPUT) begin
                idx_next = cnt_idx + ((~calc_init) ? 'd1 : 'd0);
            end else begin
                idx_next = cnt_idx + ((cnt_ite == STOP_NEURON_CNT) ? 'd1 : 'd0);
            end
        end else begin
            idx_next = 'd0;
        end
    end

    assign adr_a = word_next;
    assign bias_adr = BIAS_BASE + ((idx_next >= SIZE_OUTPUT) ? SIZE_OUTPUT - 1 : idx_next);
    assign adr_b = write_params ? PARAM_ADR : bias_adr;
    assign bias = bram_dout_b[BITWIDTH-1:0];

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

    genvar lane;
    generate
        for (lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            assign ADR_IN[lane*BITS_ADR_PORT +: BITS_ADR_PORT] = cnt_group * NUM_MULT + lane;
        end
    endgenerate
    assign data_group = DATA_IN;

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
        .DO_CALC(active_process),
        .DO_CLEAR(do_clear),
        .DO_BIAS(1'b0),
        .IN_BIAS(bias),
        .IN_WEIGHTS(bram_dout_a),
        .IN_DATA(data_group),
        .OUT_DATA(mac_dout)
    );

    // --- Results: one register per neuron, written in the order of computation (neuron j is
    //     the result at address j). ADR_OUT reads them
    integer idx_init;
    initial begin
        for (idx_init = 0; idx_init < SIZE_OUTPUT; idx_init = idx_init + 1) begin
            result[idx_init] = 'sd0;
        end
    end

    always@(posedge CLK_SYS) begin
        if(~RSTN || calc_start) begin
            wr_idx <= 'd0;
        end else if(sample_mac) begin
            result[wr_idx] <= mac_dout;
            wr_idx <= (wr_idx == SIZE_OUTPUT - 1) ? 'd0 : wr_idx + 'd1;
        end
    end

    genvar rd;
    generate
        for (rd = 0; rd < NUM_RD; rd = rd + 1) begin : g_rd
            assign DATA_OUT[rd*BITWIDTH +: BITWIDTH] = result[ADR_OUT[rd*BITS_RD_PORT +: BITS_RD_PORT]];
        end
    endgenerate

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            calc_delay <= 1'd1;
            calc_start <= 1'd0;
            calc_start_dly <= 1'd0;
            sample_mac <= 1'd0;
            start_dropped <= 1'd1;
            cnt_ite <= 'd0;
            cnt_idx <= 'd0;
            cnt_group <= 'd0;
            cnt_word <= 'd0;
            active_process <= 1'd0;
            do_calc_dly <= 1'd0;
            is_aborted <= 1'd0;
        end else begin
            cnt_word <= word_next;
            cnt_idx <= idx_next;
            if(EN && mac_busy) begin
                cnt_group <= (cnt_group == NUM_GROUPS - 1) ? 'd0 : cnt_group + 'd1;
            end else begin
                cnt_group <= 'd0;
            end
            if(EN && active_process) begin
                active_process <= !(cnt_word == NUM_WORDS);
            end else begin
                active_process <= EN && !do_calc_dly && calc_trigger_ops;
                if(active_process) begin
                    is_aborted <= 1'd1;
                end else if(EN && !do_calc_dly && calc_trigger_ops) begin
                    is_aborted <= 1'd0;
                end
                do_calc_dly <= EN && calc_trigger_ops;
            end
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;
            start_dropped <= (calc_start && !EN) || (start_dropped && !calc_trigger_ops);
            calc_start_dly <= calc_start;
            // --- With NUM_MULT == SIZE_INPUT every cycle ends a neuron, the first one has no result yet
            sample_mac <= mac_busy && (cnt_ite == STOP_NEURON_CNT) && !(NUM_MULT == SIZE_INPUT && cnt_word == 'd0);
            if(calc_trigger_ops || mac_busy) begin
                cnt_ite <= (calc_init || cnt_ite == STOP_NEURON_CNT) ? 'd0 : cnt_ite + 'd1;
            end else begin
                cnt_ite <= 'd0;
            end
        end
    end
endmodule
