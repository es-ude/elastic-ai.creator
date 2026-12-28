//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     18.09.2026, 15:47:03
// Last Change:     12.12.2026, 17:20:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Template of an array-based linear / fully connected layer, version 2 (only inference)
// Target Devices:  FPGA
// Tool Versions:   1v5
// Processing:      The rising edge of DO_CALC starts a run. Handshake (DATA_VALID, MOD_RDY, NEXT_RDY,
//                  abort with EN low) see README.
// Dependencies:    MAC (array) operator, two LUTROM_SINGLE modules (weights, bias), multipliers (DSP, LUT)
// Memory layout:   Difference to LINEAR_ARRAY: the weights and the bias are in two ROMs. The weights ROM holds
//                  the SIZE_INPUT weights of each neuron one after the other (no gaps, no bias, no unused values),
//                  and is read word-wise (NUM_MULT values) with the counter of the cycles. The bias ROM holds
//                  one value per neuron and is read with the index of the neuron. So there is only one reading
//                  port per ROM, the address needs no adder and no multiplication, and the weights ROM does not
//                  have to be built twice for a second port.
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
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values (=number of neurons)
//                  NUM_MULT        --> Number of multiplier units used in the MAC
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//                  NUM_RD          --> Number of results which are read per cycle with ADR_OUT (= NUM_MULT of the layer behind, or the number of all results to get them as one vector)
// Localparams:     BITS_OVERSIZE   --> Bits for oversizing the accumulator of the MAC, depends on the
//                                      weights and bias (default: worst case)
//////////////////////////////////////////////////////////////////////////////////


module LINEAR_ARRAY#(
    parameter integer BITWIDTH = 8,
    parameter integer SIZE_INPUT = 4,
    parameter integer SIZE_OUTPUT = 3,
    parameter integer NUM_MULT = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0,
    parameter integer NUM_RD = 1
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
    output wire DATA_VALID
);
    // --- Local parameters to set signals
    localparam integer STOP_NEURON_CNT = SIZE_INPUT / NUM_MULT - 1;

    // --- Accumulator oversizing, has to fit to BIAS and WEIGHTS
    localparam integer BITS_OVERSIZE = $clog2(SIZE_INPUT + 1);
    localparam integer BITS_WR = (SIZE_OUTPUT > 1) ? $clog2(SIZE_OUTPUT) : 1;
    localparam integer BITS_ADR_PORT = $clog2(SIZE_INPUT + 1);
    localparam integer BITS_RD_PORT = $clog2(SIZE_OUTPUT + 1);

    localparam integer NUM_WEIGHTS = SIZE_INPUT * SIZE_OUTPUT;
    localparam integer NUM_GROUPS = SIZE_INPUT / NUM_MULT;
    localparam integer BITS_ROM_ADR = (NUM_WEIGHTS > 1) ? $clog2(NUM_WEIGHTS) : 1;
    localparam integer BITS_BIAS_ADR = (SIZE_OUTPUT > 1) ? $clog2(SIZE_OUTPUT) : 1;

    // --- Internal signals
    wire [BITWIDTH-1:0] mac_dout;
    wire mac_done, mac_busy, calc_trigger_ops, calc_init, clear_ops, do_clear;
    reg active_process, do_calc_dly, is_aborted;
    reg calc_delay, calc_start, calc_start_dly, sample_mac, start_dropped;
    wire rdy_own, start_ok;
    reg [$clog2(STOP_NEURON_CNT):0] cnt_ite;
    reg [$clog2(SIZE_OUTPUT):0] cnt_idx;
    reg signed [BITWIDTH-1:0] result [0:SIZE_OUTPUT-1];
    reg [BITS_WR-1:0] wr_idx;
    wire [BITS_ROM_ADR-1:0] rom_adr;
    wire [BITS_BIAS_ADR-1:0] bias_adr;
    wire [NUM_MULT * BITWIDTH-1:0] rom_dout, data_group;
    wire [BITWIDTH-1:0] bias;
    reg [$clog2(NUM_GROUPS + 1)-1:0] cnt_group;
    reg [$clog2(NUM_WEIGHTS / NUM_MULT + 1)-1:0] cnt_word;

    assign clear_ops = ~(|cnt_ite || !mac_busy);
    assign mac_busy = active_process;
    assign mac_done = EN && !active_process && !is_aborted;
    // The first value of a run clears the accumulator, as well as the first value of each neuron
    assign do_clear = (active_process && cnt_word == 'd0) || clear_ops;
    assign calc_trigger_ops = EN && calc_start;
    assign calc_init = calc_start || calc_start_dly;
    assign DATA_VALID = mac_done && !start_dropped && cnt_idx != SIZE_OUTPUT;
    assign rdy_own = !mac_busy && cnt_idx != SIZE_OUTPUT;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);

    assign rom_adr = cnt_word;
    assign bias_adr = cnt_idx;

    LUTROM_WEIGHTS#(
        .BITWIDTH(BITWIDTH),
        .ROMWIDTH(NUM_WEIGHTS),
        .NUM_PARALLEL(NUM_MULT),
        .ALIGNED(1)
    ) WEIGHT_ROM (
        .CLK_RAM(CLK_SYS),
        .EN(1'b1),
        .ADR(rom_adr),
        .DOUT(rom_dout)
    );

    LUTROM_BIAS#(
        .BITWIDTH(BITWIDTH),
        .ROMWIDTH(SIZE_OUTPUT),
        .NUM_PARALLEL(1),
        .ALIGNED(0)
    ) BIAS_ROM (
        .CLK_RAM(CLK_SYS),
        .EN(1'b1),
        .ADR(bias_adr),
        .DOUT(bias)
    );

    // --- NUM_MULT input values of the current group (SIZE_INPUT is a multiple of NUM_MULT)
    genvar lane;
    generate
        for (lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            assign ADR_IN[lane*BITS_ADR_PORT +: BITS_ADR_PORT] = cnt_group * NUM_MULT + lane;
        end
    endgenerate
    assign data_group = DATA_IN;

    // --- Using the MAC core: the weights come as words of the ROM, the cycle counter of the layer
    //     (cnt_word) addresses them and ends the run after all words (cnt_word == NUM_WEIGHTS / NUM_MULT)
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
        .IN_WEIGHTS(rom_dout),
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

    // --- Control Sequence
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
            if(EN && mac_busy) begin
                cnt_group <= (cnt_group == NUM_GROUPS - 1) ? 'd0 : cnt_group + 'd1;
                cnt_word <= cnt_word + 'd1;
            end else begin
                cnt_group <= 'd0;
                cnt_word <= 'd0;
            end
            // --- Run of the MAC: starts with calc_trigger_ops, lasts NUM_WEIGHTS / NUM_MULT + 1 cycles
            //     (the last one only takes over the last product), EN low aborts it
            if(EN && active_process) begin
                active_process <= !(cnt_word == NUM_WEIGHTS / NUM_MULT);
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
                if(NUM_MULT == SIZE_INPUT) begin
                    cnt_idx <= cnt_idx + ((~calc_init) ? 'd1 : 'd0);
                end else begin
                    cnt_idx <= cnt_idx + ((cnt_ite == STOP_NEURON_CNT) ? 'd1 : 'd0);
                end
            end else begin
                cnt_ite <= 'd0;
                cnt_idx <= 'd0;
            end
        end
    end
endmodule
