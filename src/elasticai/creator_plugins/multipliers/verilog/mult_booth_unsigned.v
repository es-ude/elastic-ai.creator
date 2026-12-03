//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     13.11.2020 09:22:46
// Last Change:     03.12.2026, 21:23:23
// Copied on: 	    §{date_copy_created}
// Module Name:     Sequential radix-4 Booth multiplier for unsigned input
// Target Devices:  ASIC, FPGA
// Tool Versions:   1v1
// Description:     Radix-4 Booth as for signed input, with A and B extended by a zero bit to treat them
//                  as positive signed numbers. Per clock cycle three bits of B select 0, +-A or +-2A,
//                  then the product is shifted right by two. Product and multiplier share one
//                  register. A run takes NUM_STEPS = ceil((BITWIDTH + 1) / 2) clock cycles.
// Processing:      START_FLAG starts a run while no run is active. The first step is done in the
//                  clock cycle of the start. A has to be stable during the run. DRDY is low for
//                  NUM_STEPS - 1 clock cycles after the start, then Q holds the product until the
//                  next start.
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//
//////////////////////////////////////////////////////////////////////////////////

module MULT_UNSIGNED#(
    parameter integer BITWIDTH = 16
)(
    input  wire                         CLK,
    input  wire                         RSTN,
    input  wire                         START_FLAG,
    input  wire [BITWIDTH-1:0]          A,
    input  wire [BITWIDTH-1:0]          B,
    output reg                          DRDY,
    output wire [2*BITWIDTH-1:0]        Q
);
    localparam integer WIDTH_A = BITWIDTH + 1;
    localparam integer NUM_STEPS = (WIDTH_A + 1) / 2;
    localparam integer WIDTH_B = 2 * NUM_STEPS;
    localparam integer WIDTH_HIGH = WIDTH_A + 2;
    localparam integer CNT_WIDTH = (NUM_STEPS > 1) ? $clog2(NUM_STEPS) : 1;
    localparam integer NUM_LAST = NUM_STEPS - 1;
    localparam integer NUM_ONE = 1;
    localparam [CNT_WIDTH-1:0] CNT_LAST = NUM_LAST[CNT_WIDTH-1:0];
    localparam [CNT_WIDTH-1:0] CNT_ONE = NUM_ONE[CNT_WIDTH-1:0];

    reg [WIDTH_HIGH-1:0] high;
    reg [WIDTH_B-1:0] low;
    reg prev, busy;
    reg [CNT_WIDTH-1:0] count;
    wire take, one, two, neg;
    wire [WIDTH_B-1:0] b_ext, cur_low;
    wire [WIDTH_HIGH-1:0] a_ext, cur_high, addend, sum;
    wire [2:0] group;
    wire [WIDTH_B-1:0] next_low;

    assign take = START_FLAG && !busy;
    assign b_ext = {{(WIDTH_B-BITWIDTH){1'b0}}, B};
    assign a_ext = {{(WIDTH_HIGH-BITWIDTH){1'b0}}, A};
    assign cur_high = (take) ? {WIDTH_HIGH{1'b0}} : high;
    assign cur_low = (take) ? b_ext : low;
    assign group = {cur_low[1:0], (take) ? 1'b0 : prev};
    assign one = group[0] ^ group[1];
    assign two = (group == 3'b011) || (group == 3'b100);
    assign neg = group[2] && !(group[1] && group[0]);
    assign addend = (two) ? {a_ext[WIDTH_HIGH-2:0], 1'b0} : ((one) ? a_ext : {WIDTH_HIGH{1'b0}});
    assign sum = (neg) ? cur_high - addend : cur_high + addend;

    generate
        if (WIDTH_B > 2) begin : g_shift_low
            assign next_low = {sum[1:0], cur_low[WIDTH_B-1:2]};
        end else begin : g_low
            assign next_low = sum[1:0];
        end
        if (2*BITWIDTH > WIDTH_B) begin : g_q_high
            assign Q = {high[2*BITWIDTH-WIDTH_B-1:0], low};
        end else begin : g_q_low
            assign Q = low[2*BITWIDTH-1:0];
        end
    endgenerate

    always @(posedge CLK) begin
        if (!RSTN) begin
            high <= {WIDTH_HIGH{1'b0}};
            low <= {WIDTH_B{1'b0}};
            prev <= 1'b0;
            count <= {CNT_WIDTH{1'b0}};
            busy <= 1'b0;
            DRDY <= 1'b0;
        end else if (take || busy) begin
            high <= {{2{sum[WIDTH_HIGH-1]}}, sum[WIDTH_HIGH-1:2]};
            low <= next_low;
            prev <= cur_low[1];
            if (take) begin
                count <= CNT_ONE;
                busy <= (NUM_STEPS > 1);
                DRDY <= (NUM_STEPS == 1);
            end else begin
                count <= count + 1'b1;
                if (count == CNT_LAST) begin
                    busy <= 1'b0;
                    DRDY <= 1'b1;
                end
            end
        end
    end
endmodule
