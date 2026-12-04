//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     18.09.2026, 15:47:03
// Last Change:     04.12.2026, 13:02:05
// Copied on: 	    §{date_copy_created}
// Module Name:     Template of an array-based linear / fully connected layer (only inference)
// Target Devices:  FPGA
// Tool Versions:   1v4
// Processing:      The rising edge of DO_CALC starts a run. DATA_VALID is low while EN is low. EN low
//                  during a run aborts it, DATA_VALID stays low until the next complete run.
//                  After reset, DATA_VALID stays low until the first complete run.
//                  NEXT_RDY is the MOD_RDY of the following layer. MOD_RDY is only high if this layer
//                  and all following layers are ready, so the layers are chained without logic in between.
//                  DO_CALC must not depend combinationally on MOD_RDY.
// Dependencies:    MAC (array) operator, LUTROM_DUAL (weights at port A, bias at port B), multipliers (DSP, LUT)
// Memory layout:   As the BRAM of LINEAR_BRAM: per neuron SIZE_INPUT weights, the bias and NUM_MULT-1
//                  unused values, so a neuron takes SIZE_INPUT / NUM_MULT + 1 words of NUM_MULT values
//
// State: 	        Not tested!
// Improvements:    Actual rounding error at output, coming from downscaling? Add
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values (=number of neurons)
//                  NUM_MULT        --> Number of multiplier units used in the MAC
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
// Localparams:     BITS_OVERSIZE   --> Bits for oversizing the accumulator of the MAC, depends on the
//                                      weights and bias (default: worst case)
//////////////////////////////////////////////////////////////////////////////////


module LINEAR_ARRAY#(
    parameter integer BITWIDTH = 8,
    parameter integer SIZE_INPUT = 4,
    parameter integer SIZE_OUTPUT = 3,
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
    input wire signed [SIZE_INPUT* BITWIDTH-1:0] DATA_IN,
    output reg signed [SIZE_OUTPUT* BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID
);
    // --- Local parameters to set signals
    localparam integer STOP_NEURON_CNT = SIZE_INPUT / NUM_MULT - 1;

    // --- Accumulator oversizing, has to fit to BIAS and WEIGHTS
    localparam integer BITS_OVERSIZE = $clog2(SIZE_INPUT + 1);

    localparam integer NUM_WEIGHTS = SIZE_INPUT * SIZE_OUTPUT;
    localparam integer NUM_GROUPS = SIZE_INPUT / NUM_MULT;
    localparam integer NUM_PARAMS = SIZE_OUTPUT * (SIZE_INPUT + NUM_MULT);
    localparam integer BITS_ROM_ADR = (NUM_PARAMS > 1) ? $clog2(NUM_PARAMS) : 1;

    // --- Internal signals
    wire [BITWIDTH-1:0] mac_dout;
    wire mac_done, mac_busy, calc_trigger_ops, calc_init, clear_ops;
    reg calc_delay, calc_start, calc_start_dly, sample_mac, start_dropped;
    wire rdy_own, start_ok;
    reg [$clog2(STOP_NEURON_CNT):0] cnt_ite;
    reg [$clog2(SIZE_OUTPUT):0] cnt_idx;
    wire [SIZE_OUTPUT * BITWIDTH-1:0] data_out_next;
    wire [BITS_ROM_ADR-1:0] rom_adr, bias_adr;
    wire [NUM_MULT * BITWIDTH-1:0] rom_dout, weights_group;
    wire [NUM_WEIGHTS * BITWIDTH-1:0] weights_all;
    wire [BITWIDTH-1:0] bias;
    reg [$clog2(NUM_GROUPS + 1)-1:0] cnt_group;
    reg [$clog2(SIZE_OUTPUT + 1)-1:0] cnt_neuron;
    reg [$clog2(NUM_WEIGHTS / NUM_MULT + 1)-1:0] cnt_word;

    assign clear_ops = ~(|cnt_ite || !mac_busy);
    assign calc_trigger_ops = EN && calc_start;
    assign calc_init = calc_start || calc_start_dly;
    assign DATA_VALID = mac_done && !start_dropped && cnt_idx != SIZE_OUTPUT;
    assign rdy_own = !mac_busy && cnt_idx != SIZE_OUTPUT;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);

    // --- Shifting the new result into the output (a single neuron has nothing to shift)
    generate
        if (SIZE_OUTPUT == 1) begin : g_single_output
            assign data_out_next = mac_dout;
        end else begin : g_shift_output
            assign data_out_next = {mac_dout, DATA_OUT[BITWIDTH+:(SIZE_OUTPUT-1)*BITWIDTH]};
        end
    endgenerate

    assign rom_adr = cnt_word + cnt_neuron;
    assign bias_adr = cnt_idx * (SIZE_INPUT + NUM_MULT) + SIZE_INPUT;

    LUTROM_DUAL#(
        .BITWIDTH(BITWIDTH),
        .ROMWIDTH(NUM_PARAMS),
        .NUM_PARALLEL_A(NUM_MULT),
        .ALIGNED_A(1),
        .NUM_PARALLEL_B(1),
        .ALIGNED_B(0)
    ) PARAM_ROM (
        .CLK_RAM(CLK_SYS),
        .EN(1'b1),
        .ADR_A(rom_adr),
        .DOUT_A(rom_dout),
        .ADR_B(bias_adr),
        .DOUT_B(bias)
    );

    genvar lane;
    generate
        for (lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            assign weights_group[lane*BITWIDTH +: BITWIDTH] = rom_dout[(NUM_MULT-1-lane)*BITWIDTH +: BITWIDTH];
        end
    endgenerate
    assign weights_all = {(NUM_WEIGHTS / NUM_MULT){weights_group}};

    // --- Using the MAC
    MAC#(
        .BITWIDTH(BITWIDTH),
        .NUM_MULT(NUM_MULT),
        .SIZE_INPUT(NUM_WEIGHTS),
        .SIZE_DATA(SIZE_INPUT),
        .BITS_OVERSIZE(BITS_OVERSIZE),
        .BITS_SCALE_BIAS(BITS_SCALE_BIAS),
        .BITS_SCALE_DOUT(BITS_SCALE_DOUT)
    ) MAC_UNIT (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(calc_trigger_ops),
        .DO_CLEAR(clear_ops),
        .IN_BIAS(bias),
        .IN_WEIGHTS(weights_all),
        .IN_DATA(DATA_IN),
        .OUT_DATA(mac_dout),
        .DATA_RDY(mac_done),
        .BUSY(mac_busy)
    );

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
            cnt_neuron <= 'd0;
            cnt_word <= 'd0;
            DATA_OUT <= 'd0;
        end else begin
            if(EN && mac_busy) begin
                cnt_group <= (cnt_group == NUM_GROUPS - 1) ? 'd0 : cnt_group + 'd1;
                cnt_neuron <= cnt_neuron + ((cnt_group == NUM_GROUPS - 1) ? 'd1 : 'd0);
                cnt_word <= cnt_word + 'd1;
            end else begin
                cnt_group <= 'd0;
                cnt_neuron <= 'd0;
                cnt_word <= 'd0;
            end
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;
            start_dropped <= (calc_start && !EN) || (start_dropped && !calc_trigger_ops);
            calc_start_dly <= calc_start;
            DATA_OUT <= (sample_mac) ? data_out_next : DATA_OUT;
            sample_mac <= mac_busy && (cnt_ite == STOP_NEURON_CNT);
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
