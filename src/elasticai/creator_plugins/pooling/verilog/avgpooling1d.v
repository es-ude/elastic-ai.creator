//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.11.2026
// Last Change:     12.12.2026, 12:10:00
// Copied on: 	    §{date_copy_created}
// Module Name:     1D Average-Pooling used in DNN, serial version
// Target Devices:  ASIC / FPGA
// Tool Versions:   2v0
// Processing:      The rising edge of DO_CALC starts a run, one value per cycle is read, one adder. Handshake (DATA_VALID, MOD_RDY, NEXT_RDY, abort with EN low) see README.
//                  Cycles: NUM_CHANNELS * NUM_WINDOWS * KERNEL_SIZE.
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY and CONV1D), so the address a of the
//                  read ports is the element N-1-a of the software layer (N inputs or outputs). Input and output
//                  are [NUM_CHANNELS][NUM_INPUTS] and [NUM_CHANNELS][NUM_WINDOWS], channel by channel.
// Data ports:      ADR_IN          --> (out) address of the input value, $clog2(NUM_CHANNELS*NUM_INPUTS + 1) bits wide
//                  DATA_IN         --> (in) input value of the address, combinational read, valid in the cycle of
//                                      the address
//                  ADR_OUT         --> (in) NUM_RD addresses of results, $clog2(NUM_CHANNELS*NUM_WINDOWS + 1) bits each
//                  DATA_OUT        --> (out) NUM_RD results, combinational read, valid with DATA_VALID
// Parameters:      BITWIDTH        --> Bitwidth of input and output data
//                  NUM_INPUTS      --> Sequence length per channel
//                  NUM_CHANNELS    --> Number of channels
//                  KERNEL_SIZE     --> Size of the pooling window (<= NUM_INPUTS, power of two (the average is a shift, rounded down))
//                  STRIDE          --> Step between two windows (>= 1)
//                  NUM_RD          --> Number of results which are read per cycle with ADR_OUT (= NUM_MULT of the
//                                      layer behind, or the number of words which are read from the network)
//////////////////////////////////////////////////////////////////////////////////

module AVGPOOLING1D#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_INPUTS = 4,
    parameter integer NUM_CHANNELS = 1,
    parameter integer KERNEL_SIZE = 2,
    parameter integer STRIDE = 2,
    parameter integer NUM_RD = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [$clog2(NUM_CHANNELS*NUM_INPUTS + 1)-1:0] ADR_IN,
    input wire signed [BITWIDTH-1:0] DATA_IN,
    input wire [NUM_RD*$clog2(NUM_CHANNELS*((NUM_INPUTS-KERNEL_SIZE)/STRIDE+1) + 1)-1:0] ADR_OUT,
    output wire [NUM_RD*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID
);
    localparam integer NUM_WINDOWS = (NUM_INPUTS - KERNEL_SIZE) / STRIDE + 1;
    localparam integer SIZE_OUTPUT = NUM_CHANNELS * NUM_WINDOWS;
    localparam integer SKIP = (NUM_INPUTS - KERNEL_SIZE) % STRIDE;
    localparam integer BITS_ADR = $clog2(NUM_CHANNELS*NUM_INPUTS + 1);
    localparam integer BITS_OUT = $clog2(SIZE_OUTPUT + 1);
    localparam integer BITS_K = (KERNEL_SIZE > 1) ? $clog2(KERNEL_SIZE) : 1;
    localparam integer BITS_WIN = (NUM_WINDOWS > 1) ? $clog2(NUM_WINDOWS) : 1;
    localparam integer SHIFT = (KERNEL_SIZE > 1) ? $clog2(KERNEL_SIZE) : 0;
    localparam integer ACC_WIDTH = BITWIDTH + SHIFT;

    reg busy, done, do_calc_dly;
    reg [BITS_K-1:0] cnt_k;
    reg [BITS_WIN-1:0] cnt_win;
    reg [BITS_OUT-1:0] cnt_out;
    reg [BITS_ADR-1:0] ch_base, win_base;
    reg signed [ACC_WIDTH-1:0] acc;
    reg signed [BITWIDTH-1:0] result [0:SIZE_OUTPUT-1];
    wire start_req, ready, start, last_k, last_win, last_out;
    wire signed [ACC_WIDTH-1:0] acc_next;
    wire signed [BITWIDTH-1:0] pooled;

    assign start_req = EN && DO_CALC && !do_calc_dly;
    assign ready = !busy && NEXT_RDY;
    assign start = start_req && ready;
    assign MOD_RDY = ready && !start_req;
    assign DATA_VALID = EN && done;
    assign ADR_IN = win_base + cnt_k;
    assign last_k = (cnt_k == KERNEL_SIZE - 1);
    assign last_win = (cnt_win == NUM_WINDOWS - 1);
    assign last_out = (cnt_out == SIZE_OUTPUT - 1);
    assign acc_next = ((cnt_k == 'd0) ? 'sd0 : acc) + DATA_IN;
    assign pooled = acc_next >>> SHIFT;

    genvar rd;
    generate
        for (rd = 0; rd < NUM_RD; rd = rd + 1) begin : g_rd
            wire [BITS_OUT-1:0] adr;
            assign adr = ADR_OUT[rd*BITS_OUT +: BITS_OUT];
            assign DATA_OUT[rd*BITWIDTH +: BITWIDTH] = (adr < SIZE_OUTPUT) ? result[adr] : 'sd0;
        end
    endgenerate

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            busy <= 1'b0;
            done <= 1'b0;
            do_calc_dly <= 1'b0;
            cnt_k <= 'd0;
            cnt_win <= 'd0;
            cnt_out <= 'd0;
            ch_base <= 'd0;
            win_base <= SKIP;
            acc <= 'sd0;
        end else begin
            do_calc_dly <= (EN) ? DO_CALC : do_calc_dly;
            if(busy) begin
                if(EN) begin
                    acc <= acc_next;
                    if(last_k) begin
                        result[cnt_out] <= pooled;
                        cnt_k <= 'd0;
                        cnt_out <= (last_out) ? 'd0 : cnt_out + 'd1;
                        busy <= !last_out;
                        done <= last_out;
                        if(last_win) begin
                            cnt_win <= 'd0;
                            ch_base <= (last_out) ? 'd0 : ch_base + NUM_INPUTS;
                            win_base <= (last_out) ? SKIP : ch_base + NUM_INPUTS + SKIP;
                        end else begin
                            cnt_win <= cnt_win + 'd1;
                            win_base <= win_base + STRIDE;
                        end
                    end else begin
                        cnt_k <= cnt_k + 'd1;
                    end
                end else begin
                    busy <= 1'b0;
                    cnt_k <= 'd0;
                    cnt_win <= 'd0;
                    cnt_out <= 'd0;
                    ch_base <= 'd0;
                    win_base <= SKIP;
                end
            end else if(start) begin
                busy <= 1'b1;
                done <= 1'b0;
            end
        end
    end
endmodule
