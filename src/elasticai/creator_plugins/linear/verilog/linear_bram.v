//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     21.10.2026, 17:23:01
// Last Change:     04.12.2026, 13:02:05
// Copied on: 	    §{date_copy_created}
// Module Name:     Template of a BRAM-used linear / fully connected layer (only inference)
// Target Devices:  FPGA
// Tool Versions:   1v2
// Processing:      Same interface as LINEAR_ARRAY, the rising edge of DO_CALC starts a run. DATA_IN has
//                  to be stable during a run. DATA_VALID is low while EN is low. EN low during a run
//                  aborts it, DATA_VALID stays low until the next complete run.
//                  After reset, DATA_VALID stays low until the first complete run.
//                  Weights and bias are streamed from one dual
//                  port BRAM into the MAC without gaps. The bias is the last word of each neuron, so a
//                  run takes SIZE_OUTPUT * (SIZE_INPUT / NUM_MULT + 1) + 2 cycles, which is one cycle
//                  per neuron more than LINEAR_ARRAY.
//                  The BRAM holds one value per address: port A feeds the first multiplier, port B
//                  the second one (if NUM_MULT = 2), so NUM_MULT is limited to 2.
//                  While idle port B is used from outside to overwrite weights and bias: while MOD_RDY
//                  is high and no run is starting, PARAM_DIN is written to the address PARAM_ADR with
//                  PARAM_WE on each posedge (also with EN low). Writes during a calculation are
//                  ignored. Tie PARAM_WE to zero if unused.
//                  NEXT_RDY is the MOD_RDY of the following layer. MOD_RDY is only high if this layer
//                  and all following layers are ready, so the layers are chained without logic in between.
//                  DO_CALC must not depend combinationally on MOD_RDY.
// Dependencies:    MAC (BRAM) operator, BRAM_DUAL, multipliers (DSP, LUT)
//
// State: 	        Not tested!
// Improvements:    Actual rounding error at output, coming from downscaling? Add
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  SIZE_INPUT      --> Number of input values (divisible by NUM_MULT)
//                  SIZE_OUTPUT     --> Number of output values (=number of neurons)
//                  NUM_MULT        --> Number of multiplier units used in the MAC (1 or 2)
//                  BITS_SCALE_BIAS --> Bits for left-shifting the input bias value (to apply FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//                  BRAM_PATH       --> File with the content of the BRAM (if "" not initialized). A relative
//                                      path counts from the working directory of the tool
// Memory content:  Each neuron has a block of SIZE_INPUT + NUM_MULT words, neuron j starts at address
//                  j * (SIZE_INPUT + NUM_MULT):
//                    offset 0 ... SIZE_INPUT - 1:  weight of input i
//                    offset SIZE_INPUT:            bias
//                    offset SIZE_INPUT + 1:        unused, only for NUM_MULT = 2
//                  Input i is DATA_IN[i * BITWIDTH +: BITWIDTH], neuron j is DATA_OUT[j * BITWIDTH +: BITWIDTH]
//////////////////////////////////////////////////////////////////////////////////


module LINEAR_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer SIZE_INPUT = 4,
    parameter integer SIZE_OUTPUT = 3,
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
    input wire signed [SIZE_INPUT* BITWIDTH-1:0] DATA_IN,
    output reg signed [SIZE_OUTPUT* BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [$clog2(SIZE_OUTPUT * (SIZE_INPUT + NUM_MULT))-1:0] PARAM_ADR,
    input wire [BITWIDTH-1:0] PARAM_DIN
);
    localparam integer NUM_GROUPS_NEURON = SIZE_INPUT / NUM_MULT + 1;
    localparam integer NUM_WORDS_NEURON = NUM_GROUPS_NEURON * NUM_MULT;
    localparam integer STOP_NEURON_CNT = NUM_GROUPS_NEURON - 1;

    localparam integer RAM_DEPTH = SIZE_OUTPUT * NUM_WORDS_NEURON;
    localparam integer ADR_WIDTH = $clog2(RAM_DEPTH);
    localparam integer MAC_ADR_WIDTH = $clog2(SIZE_OUTPUT * NUM_GROUPS_NEURON);

    localparam integer BITS_OVERSIZE = $clog2(SIZE_INPUT + 1);

    wire [BITWIDTH-1:0] mac_dout;
    wire mac_done, mac_busy, calc_trigger_ops, calc_init, clear_ops;
    reg calc_delay, calc_start, calc_start_dly, sample_mac, start_dropped;
    wire rdy_own, start_ok;
    reg [$clog2(STOP_NEURON_CNT):0] cnt_ite;
    reg [$clog2(SIZE_OUTPUT):0] cnt_idx;
    wire [SIZE_OUTPUT * BITWIDTH-1:0] data_out_next;
    wire write_params;
    wire [MAC_ADR_WIDTH-1:0] mac_adr;
    wire [ADR_WIDTH-1:0] mac_adr_a, mac_adr_b;
    wire [BITWIDTH-1:0] bram_dout_a, bram_dout_b;
    wire [NUM_MULT* BITWIDTH-1:0] bram_dout;

    assign clear_ops = ~(|cnt_ite || !mac_busy);
    assign calc_trigger_ops = EN && calc_start;
    assign calc_init = calc_start || calc_start_dly;
    assign DATA_VALID = mac_done && !start_dropped && cnt_idx != SIZE_OUTPUT;
    assign rdy_own = !mac_busy && cnt_idx != SIZE_OUTPUT;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign write_params = rdy_own && !calc_trigger_ops && PARAM_WE;

    generate
        if (SIZE_OUTPUT == 1) begin : g_single_output
            assign data_out_next = mac_dout;
        end else begin : g_shift_output
            assign data_out_next = {mac_dout, DATA_OUT[BITWIDTH+:(SIZE_OUTPUT-1)*BITWIDTH]};
        end
    endgenerate

    assign mac_adr_a = mac_adr * NUM_MULT;
    assign mac_adr_b = mac_adr * NUM_MULT + (NUM_MULT - 1);

    generate
        if (NUM_MULT == 1) begin : g_one_multiplier
            assign bram_dout = bram_dout_a;
        end else begin : g_two_multipliers
            assign bram_dout = {bram_dout_b, bram_dout_a};
        end
    endgenerate

    BRAM_DUAL#(
        .BITWIDTH(BITWIDTH),
        .RAMWIDTH(RAM_DEPTH),
        .DATAFILE(BRAM_PATH)
    ) WEIGHT_MEM (
        .CLK_RAM(CLK_SYS),
        .EN(EN || write_params),
        .WE_A(1'b0),
        .WE_B(write_params),
        .ADR_A(mac_adr_a),
        .ADR_B((write_params) ? PARAM_ADR : mac_adr_b),
        .DIN_A({BITWIDTH{1'b0}}),
        .DIN_B(PARAM_DIN),
        .DOUT_A(bram_dout_a),
        .DOUT_B(bram_dout_b)
    );

    MAC_BRAM#(
        .BITWIDTH(BITWIDTH),
        .NUM_MULT(NUM_MULT),
        .SIZE_INPUT(RAM_DEPTH),
        .BITS_OVERSIZE(BITS_OVERSIZE),
        .BITS_SCALE_BIAS(BITS_SCALE_BIAS),
        .BITS_SCALE_DOUT(BITS_SCALE_DOUT),
        .INDEX_BITWIDTH(MAC_ADR_WIDTH),
        .BIAS_PERIOD(NUM_GROUPS_NEURON),
        .SIZE_DATA(SIZE_INPUT)
    ) MAC_UNIT (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(calc_trigger_ops),
        .DO_CLEAR(clear_ops),
        .ADR_START({MAC_ADR_WIDTH{1'b0}}),
        .IN_BIAS({BITWIDTH{1'b0}}),
        .IN_DATA(DATA_IN),
        .BRAM_ADR(mac_adr),
        .BRAM_DATA(bram_dout),
        .OUT_DATA(mac_dout),
        .DATA_RDY(mac_done),
        .BUSY(mac_busy)
    );

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            calc_delay <= 1'd1;
            calc_start <= 1'd0;
            calc_start_dly <= 1'd0;
            sample_mac <= 1'd0;
            start_dropped <= 1'd1;
            cnt_ite <= 'd0;
            cnt_idx <= 'd0;
            DATA_OUT <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= EN && DO_CALC && !calc_delay && start_ok;
            start_dropped <= (calc_start && !EN) || (start_dropped && !calc_trigger_ops);
            calc_start_dly <= calc_start;
            DATA_OUT <= (sample_mac) ? data_out_next : DATA_OUT;
            sample_mac <= mac_busy && (cnt_ite == STOP_NEURON_CNT);
            if(calc_trigger_ops || mac_busy) begin
                cnt_ite <= (calc_init || cnt_ite == STOP_NEURON_CNT) ? 'd0 : cnt_ite + 'd1;
                cnt_idx <= cnt_idx + ((cnt_ite == STOP_NEURON_CNT) ? 'd1 : 'd0);
            end else begin
                cnt_ite <= 'd0;
                cnt_idx <= 'd0;
            end
        end
    end
endmodule
