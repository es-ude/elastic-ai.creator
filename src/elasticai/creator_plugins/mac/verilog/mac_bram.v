//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date:     13.07.2026 09:22:58
// Last Change:     29.11.2026, 15:58:12
// Copied on: 	    §{date_copy_created}
// Module Name:     Multiply-Accumulate Operator for BRAM Processing
// Target Devices:  FPGA / ASIC (call LUT-based multiplier with custom integration)
// Tool Versions:   2v0
// Description:     Performing a MAC Operation on Device (with Clamping, Pipelined Multiplier and Parallisation)
// Processing:      Same interface behaviour and timing as MAC (array), but the weights are read from a BRAM
//                  with one cycle read latency (e.g. BRAM_DUAL) instead of IN_WEIGHTS.
//                  While idle BRAM_ADR points to ADR_START, so the first weights are already available
//                  when the run starts. During a run one weight word per cycle is streamed without gaps.
//                  The BRAM has to read in every idle cycle, including the one with DO_CALC.
//                  ADR_START has to be stable from the cycle with DO_CALC until DATA_RDY.
//                  DATA_RDY is low while EN is low. EN low during a run aborts it, DATA_RDY then
//                  stays low until the next run is complete. BUSY does not depend on EN.
// Dependencies:    BRAM with ceil(SIZE_INPUT / NUM_MULT) words starting at ADR_START
//                  (weight i in bits [(i % NUM_MULT) * BITWIDTH +: BITWIDTH] of word i / NUM_MULT)
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  NUM_MULT        --> Number of used multiplier in parallel
//                  SIZE_INPUT      --> Length of used data
//                  BITS_SCALE_BIAS --> Bits for "left-shifting" the input bias
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (to apply FxP)
//                  INDEX_BITWIDTH  --> Bitwidth of the BRAM address
//                  BIAS_PERIOD     --> If > 0: in the last of each BIAS_PERIOD words, the lowest value
//                                      of the BRAM is a bias which is added instead of the products.
//                                      IN_DATA then holds one period only and is used again in each one
//                  SIZE_DATA       --> Number of values of IN_DATA (default: SIZE_INPUT, with
//                                      BIAS_PERIOD all words of a period except the bias word)
//                  BITS_OVERSIZE   --> Bits for oversizing the accumulator width (default, worst case = $clog2(SIZE_INPUT + 1))
//////////////////////////////////////////////////////////////////////////////////


module MAC_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_MULT = 2,
    parameter integer SIZE_INPUT = 2,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0,
    parameter integer INDEX_BITWIDTH = 4,
    parameter integer BIAS_PERIOD = 0,
    parameter integer SIZE_DATA = (BIAS_PERIOD > 1) ? (BIAS_PERIOD - 1) * NUM_MULT : SIZE_INPUT,
    parameter integer BITS_OVERSIZE = $clog2(SIZE_INPUT + 1)
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CLEAR,
    input wire DO_CALC,
    input wire [INDEX_BITWIDTH-1:0] ADR_START,
    input wire signed [BITWIDTH-1:0] IN_BIAS,
    input wire signed [SIZE_DATA* BITWIDTH-1:0] IN_DATA,
    output wire [INDEX_BITWIDTH-1:0] BRAM_ADR,
    input wire [NUM_MULT* BITWIDTH-1:0] BRAM_DATA,
    output wire signed [BITWIDTH-1:0] OUT_DATA,
    output wire DATA_RDY,
    output wire BUSY
);
    localparam integer NUM_CYC_COMPLETE = (SIZE_INPUT + NUM_MULT - 1) / NUM_MULT;
    localparam integer NUM_CYC_DATA = (BIAS_PERIOD > 0) ? BIAS_PERIOD : NUM_CYC_COMPLETE;
    localparam integer NUM_ZERO_PADDING = NUM_CYC_DATA * NUM_MULT - SIZE_DATA;
    localparam integer NUM_CYC_CNTSTOP = NUM_CYC_COMPLETE;

    // --- Definition of internal signals and register
    reg do_calc_dly;
    reg active_process;
    reg is_aborted;
    reg [$clog2(NUM_CYC_CNTSTOP):0] cnt_cyc_calc;

    wire [(SIZE_DATA + NUM_ZERO_PADDING)* BITWIDTH -'d1:0] padded_input_data;
    generate
        if (NUM_ZERO_PADDING > 0) begin : g_padding
            assign padded_input_data = {{(NUM_ZERO_PADDING* BITWIDTH){1'd0}}, IN_DATA};
        end else begin : g_no_padding
            assign padded_input_data = IN_DATA;
        end
    endgenerate

    assign BRAM_ADR = ADR_START + ((active_process && (cnt_cyc_calc + 'd1 < NUM_CYC_COMPLETE)) ? (cnt_cyc_calc + 'd1) : 'd0);

    wire is_weight_data;
    wire signed [NUM_MULT* BITWIDTH-'d1:0] pipeline_input_a;
    wire signed [NUM_MULT* BITWIDTH-'d1:0] pipeline_input_b;

    assign is_weight_data = (cnt_cyc_calc < NUM_CYC_COMPLETE);
    assign pipeline_input_b = (is_weight_data) ? BRAM_DATA : 'd0;

    localparam integer CNT_BIAS_WIDTH = $clog2((BIAS_PERIOD > 1) ? BIAS_PERIOD : 2);
    reg [CNT_BIAS_WIDTH-1:0] cnt_bias;
    generate
        if (BIAS_PERIOD > 0) begin : g_data_per_period
            assign pipeline_input_a = (is_weight_data) ? padded_input_data[(cnt_bias * NUM_MULT*BITWIDTH)+: NUM_MULT*BITWIDTH] : 'd0;
        end else begin : g_data_complete
            assign pipeline_input_a = (is_weight_data) ? padded_input_data[(cnt_cyc_calc * NUM_MULT*BITWIDTH)+: NUM_MULT*BITWIDTH] : 'd0;
        end
    endgenerate
    wire is_bias_data;
    assign is_bias_data = (BIAS_PERIOD > 0) && is_weight_data && (cnt_bias == BIAS_PERIOD - 1);

    // --- Computing the math operation
    wire do_operation, do_clear_mac;
    assign do_operation = active_process;
    assign do_clear_mac = (active_process && (cnt_cyc_calc == 'd0)) || DO_CLEAR;
    assign DATA_RDY = EN && !active_process && !is_aborted;
    assign BUSY = active_process;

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
        .DO_CLEAR(do_clear_mac),
        .DO_BIAS(is_bias_data),
        .IN_BIAS(IN_BIAS),
        .IN_DATA(pipeline_input_a),
        .IN_WEIGHTS(pipeline_input_b),
        .OUT_DATA(OUT_DATA)
    );

    // --- Controlling the operations data workflow
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            active_process <= 1'd0;
            cnt_cyc_calc <= 'd0;
            cnt_bias <= 'd0;
            do_calc_dly <= 1'd0;
            is_aborted <= 1'd0;
        end else begin
            if(EN && active_process) begin
                // --- State: Do Calculation
                active_process <= !(cnt_cyc_calc == NUM_CYC_CNTSTOP);
                cnt_cyc_calc <= cnt_cyc_calc + 'd1;
                cnt_bias <= (cnt_bias == BIAS_PERIOD - 1) ? 'd0 : cnt_bias + 'd1;
                do_calc_dly <= do_calc_dly;
            end else begin
                // --- State: Hold data
                active_process <= EN && !do_calc_dly && DO_CALC;
                if(active_process) begin
                    is_aborted <= 1'd1;
                end else if(EN && !do_calc_dly && DO_CALC) begin
                    is_aborted <= 1'd0;
                end
                cnt_cyc_calc <= 'd0;
                cnt_bias <= 'd0;
                do_calc_dly <= EN && DO_CALC;
            end
        end
    end
endmodule
