//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date:     13.07.2026 09:22:58
// Last Change:     29.11.2026, 16:37:20
// Copied on: 	    §{date_copy_created}
// Module Name:     Multiply-Accumulate Operator for BRAM Processing with Delta-Weights
// Target Devices:  FPGA / ASIC (call LUT-based multiplier with custom integration)
// Tool Versions:   1v2
// Description:     Performing a MAC Operation on Device (with Clamping, Pipelined Multiplier and Parallisation)
// Processing:      Data applied on posedge clk
//                  BRAM with one cycle read latency, in idle the initial weight is addressed
//                  First cycle --> store initial weight and address the bias
//                  Second cycle --> load bias into MAC output
//                  Afterwards --> pipelined MAC operation (latency = INPUT_NUM_DATA / NUM_MULT_PARALLEL + 4)
// Dependencies:    Parameter ordering in BRAM (delta weights, initial weight, bias)
//                  INPUT_RAMWIDTH >= INPUT_BITWIDTH, INPUT_NUM_DATA divisible by NUM_MULT_PARALLEL
//
// State: 	        Not tested!
// Improvements:    Taking more samples from BRAM (direct compression)
// Parameters:      INPUT_BITWIDTH --> Bitwidth of input data
//                  INPUT_RAMWIDTH --> Bitwidth of the data, loaded from BRAM
//                  INPUT_DELTAWIDTH --> Bitwidth of the compressed weights
//                  INPUT_NUM_DATA --> Length of used data samples
//                  NUM_MULT_PARALLEL --> Number of used multiplier in parallel
//                  INDEX_WEIGHTS_START --> Index of first weight in BRAM
//                  INDEX_BITWIDTH --> Counter bitwidth of the BRAM index selector
//                  DELTA_MODE --> Selection of the decompression mode (0=consecutive, 1=fixed-reference)
//////////////////////////////////////////////////////////////////////////////////


module MAC_DELTA#(
    parameter integer INPUT_BITWIDTH = 8,
    parameter integer INPUT_RAMWIDTH = 8,
    parameter integer INPUT_DELTAWIDTH = 4,
    parameter integer INPUT_NUM_DATA = 2,
    parameter integer NUM_MULT_PARALLEL = 2,
    parameter integer INDEX_WEIGHTS_START = 0,
    parameter integer INDEX_BITWIDTH = 4,
    parameter integer DELTA_MODE = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire RNW_BRAM,
    output wire [(NUM_MULT_PARALLEL * INDEX_BITWIDTH)-'d1:0] IDX_BRAM,
    input wire signed [(NUM_MULT_PARALLEL* INPUT_RAMWIDTH) -'d1:0] IN_BRAM,
    input wire signed [(NUM_MULT_PARALLEL* INPUT_BITWIDTH) -'d1:0] IN_DATA,
    output wire signed [(2* INPUT_BITWIDTH) -'d1:0] OUT_DATA,
    output wire DATA_RDY
);
    localparam integer NUM_K_PIPELINE_STAGE = 2;
    localparam integer NUM_CYC_DATA = INPUT_NUM_DATA / NUM_MULT_PARALLEL;
    localparam integer NUM_CYC_CNTSTOP = 1 + NUM_CYC_DATA + NUM_K_PIPELINE_STAGE;
    localparam integer INDEX_INITIAL_WEIGHT = INDEX_WEIGHTS_START + INPUT_NUM_DATA;
    localparam integer INDEX_BIAS = INDEX_INITIAL_WEIGHT + 1;

    // --- Definition of internal signals and register
    reg do_calc_dly;
    reg do_operation;
    reg is_aborted;
    reg [$clog2(NUM_CYC_CNTSTOP):0] cnt_cyc_calc;

    // --- Interfacing the BRAM with the MAC core
    reg signed [INPUT_BITWIDTH-1:0] initial_weight;
    wire signed [INPUT_BITWIDTH-1:0] bias_bram;
    wire signed [(NUM_MULT_PARALLEL*INPUT_BITWIDTH)-1:0] piped_data;
    wire signed [(NUM_MULT_PARALLEL*INPUT_DELTAWIDTH)-1:0] piped_wght;
    wire is_first_cycle, do_address_weights, is_data_valid;

    // The BRAM delivers the data one cycle after applying the address
    assign is_first_cycle = do_operation && (cnt_cyc_calc == 'd0);
    assign do_address_weights = (cnt_cyc_calc >= 'd1) && (cnt_cyc_calc <= NUM_CYC_DATA);
    assign is_data_valid = (cnt_cyc_calc >= 'd2) && (cnt_cyc_calc <= NUM_CYC_DATA + 1);

    genvar g;
    generate
        for (g = 0; g < NUM_MULT_PARALLEL; g = g + 1) begin : gen_addr_wght
            assign IDX_BRAM[(g+1)*INDEX_BITWIDTH-1 -: INDEX_BITWIDTH] =
                (do_address_weights) ? INDEX_WEIGHTS_START + (cnt_cyc_calc - 'd1)*NUM_MULT_PARALLEL + g :
                ((is_first_cycle) ? INDEX_BIAS : INDEX_INITIAL_WEIGHT);
            assign piped_wght[g*INPUT_DELTAWIDTH+: INPUT_DELTAWIDTH] =
                (is_data_valid) ? IN_BRAM[g*INPUT_RAMWIDTH+: INPUT_DELTAWIDTH] : 'd0;
        end
    endgenerate
    assign bias_bram = IN_BRAM[INPUT_BITWIDTH-1:0];
    assign RNW_BRAM = 'd0;
    assign piped_data = (is_data_valid) ? IN_DATA : 'sd0;

    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            initial_weight <= 'sd0;
        end else if(is_first_cycle) begin
            initial_weight <= IN_BRAM[INPUT_BITWIDTH-1:0];
        end
    end

    // --- Computing the math operation
    assign DATA_RDY = EN && !do_operation && !is_aborted;

    MAC_DELTA_CORE#(
        .INPUT_BITWIDTH(INPUT_BITWIDTH),
        .INPUT_DELTAWIDTH(INPUT_DELTAWIDTH),
        .NUM_MULT_PARALLEL(NUM_MULT_PARALLEL),
        .NUM_SUM_OVERSIZE((INPUT_NUM_DATA > 1) ? $clog2(INPUT_NUM_DATA) : 1),
        .DELTA_MODE(DELTA_MODE)
    ) MAC_UNIT (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(do_operation && !is_first_cycle),
        .IN_BIAS(bias_bram),
        .INITIAL_WEIGHT(initial_weight),
        .IN_DATA(piped_data),
        .IN_WEIGHTS(piped_wght),
        .OUT_DATA(OUT_DATA)
    );

    // --- Controlling the operations data workflow
    integer i0;
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_operation <= 1'd0;
            cnt_cyc_calc <= 'd0;
            do_calc_dly <= 1'd0;
            is_aborted <= 1'd0;
        end else begin
            if(!EN) begin
                do_operation <= 1'd0;
                cnt_cyc_calc <= 'd0;
                do_calc_dly <= 1'd0;
                if(do_operation) is_aborted <= 1'd1;
            end else if(do_operation) begin
                // --- State: Do Calculation
                do_operation <= !(cnt_cyc_calc == NUM_CYC_CNTSTOP);
                cnt_cyc_calc <= cnt_cyc_calc + 'd1;
                do_calc_dly <= do_calc_dly;
            end else begin
                // --- State: Hold data
                do_operation <= !do_calc_dly && DO_CALC;
                if(!do_calc_dly && DO_CALC) is_aborted <= 1'd0;
                cnt_cyc_calc <= 'd0;
                do_calc_dly <= DO_CALC;
            end
        end
    end
endmodule
