//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Create Date:     28.12.2026
// Module Name:     SKELETON_ACT_FUNC
// Target Devices:  FPGA
// Description:     Skeleton for operating an activation function (combinational module with the ports A and Q) in the test
//                  environment of elasticAI.hw_measurements (test_dut.v). It has the interface of SKELETON_NETWORK: the
//                  values are written, a run replaces each of them with the result of the activation function.
// Dependencies:    ACT_FUNC_TOP is replaced by the activation function and the local parameters are set by
//                  write_act_func_skeleton() (network_skeleton.py of the skeleton plugin)
//
// State:           Tested successfully (on 28.12.2026)
// Address map:     Write address i:    value i (the lower BITWIDTH_IN bits are used)
//                  Read address i:     result i (sign extended)
// Start:           TRGG_START_CALC is high for one clock cycle, one value is calculated in each clock cycle
// Parameters:      BITWIDTH_SYS    --> Bitwidth of the data bus (at least BITWIDTH_IN and BITWIDTH_OUT)
//                  BITWIDTH_ADR    --> Bitwidth of the address
// Local ones:      BITWIDTH_IN     --> Bitwidth of the input
//                  BITWIDTH_OUT    --> Bitwidth of the output
//                  NUM_VALUES      --> Number of values of one run (power of two)
//////////////////////////////////////////////////////////////////////////////////

module SKELETON_ACT_FUNC#(
    parameter integer BITWIDTH_SYS = 16,
    parameter integer BITWIDTH_ADR = 6
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire TRGG_START_CALC,
    input wire RnW,
    input wire [BITWIDTH_ADR-1:0] ADR,
    input wire [BITWIDTH_SYS-1:0] DATA_IN,
    output wire [BITWIDTH_SYS-1:0] DATA_OUT,
    output wire [37:0] DATA_HEAD,
    output wire [63:0] DATA_ID,
    output wire BUSY,
    output wire MOD_RDY,
    output wire DOWNSTREAM_READY
);

    localparam integer BITWIDTH_IN = 8;
    localparam integer BITWIDTH_OUT = 8;
    localparam integer NUM_VALUES = 64;
    localparam integer BITS_CNT = $clog2(NUM_VALUES);
    // Hash of the files of the activation function, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] SKELETON_ID = 64'h0000000000000000;

    assign DATA_ID = SKELETON_ID;
    assign DATA_HEAD = {4'd7, NUM_VALUES[11:0], NUM_VALUES[11:0], BITWIDTH_IN[4:0], BITWIDTH_OUT[4:0]};

    wire select = RSTN && EN;
    reg is_busy, is_done, do_store;
    reg [BITS_CNT-1:0] cnt_read, cnt_store;

    assign BUSY = is_busy;
    assign MOD_RDY = !is_busy;
    assign DOWNSTREAM_READY = is_done;

    // --- Memory for the values and the results (block RAM with synchronous read)
    reg [BITWIDTH_SYS-1:0] memory [0:NUM_VALUES-1];
    reg [BITWIDTH_SYS-1:0] value;
    wire signed [BITWIDTH_OUT-1:0] result;
    wire signed [BITWIDTH_SYS-1:0] result_extended = result;
    wire [BITS_CNT-1:0] adr_read = is_busy ? cnt_read : ADR[BITS_CNT-1:0];
    wire [BITS_CNT-1:0] adr_write = is_busy ? cnt_store : ADR[BITS_CNT-1:0];
    wire do_write = is_busy ? do_store : (select && !RnW && (ADR < NUM_VALUES));

    assign DATA_OUT = value;
    always@(posedge CLK_SYS) begin
        if(do_write) memory[adr_write] <= is_busy ? result_extended : DATA_IN;
        value <= memory[adr_read];
    end

    ACT_FUNC_TOP#(
        .NUM_INPUTS(1)
    ) ACT_FUNC (
        .A(value[BITWIDTH_IN-1:0]),
        .Q(result)
    );

    // --- Control lines: the result of a value is stored one clock cycle after reading it
    always@(posedge CLK_SYS) begin
        if(!select) begin
            is_busy <= 1'd0;
            is_done <= 1'd0;
            do_store <= 1'd0;
            cnt_read <= 'd0;
            cnt_store <= 'd0;
        end else if(TRGG_START_CALC) begin
            is_busy <= 1'd1;
            is_done <= 1'd0;
            do_store <= 1'd0;
            cnt_read <= 'd0;
        end else if(is_busy) begin
            do_store <= 1'd1;
            cnt_read <= cnt_read + 'd1;
            cnt_store <= cnt_read;
            if(do_store && (cnt_store == NUM_VALUES - 1)) begin
                is_busy <= 1'd0;
                is_done <= 1'd1;
                do_store <= 1'd0;
            end
        end
    end
endmodule
