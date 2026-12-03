//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     03.12.2026, 09:14:32
// Last Change:     03.12.2026, 21:23:26
// Copied on: 	    §{date_copy_created}
// Module Name:     Computation Core for Multiply-Accumulate Operator with sequential multipliers
// Target Devices:  FPGA / ASIC
// Tool Versions:   1v0
// Description:     Same arithmetic as MAC_CORE (bias load with rounding, accumulation, clamping), but
//                  the NUM_MULT products of one step come from sequential radix-4 Booth multipliers
//                  (MULT_SIGNED of mult_booth_signed.v). This saves the area of the combinational
//                  multipliers at the cost of NUM_STEPS = ceil(BITWIDTH / 2) clock cycles per step.
// Processing:      A step starts at the rising edge with EN, DO_CALC and RDY high. RDY is low for
//                  NUM_STEPS - 1 clock cycles. The products of a step are accumulated at the rising
//                  edge after RDY went high, at the same time as the next step starts, so back-to-back
//                  steps take NUM_STEPS clock cycles each. IN_WEIGHTS has to be stable while RDY is
//                  low, IN_DATA and IN_BIAS are taken at the start.
//                  DO_CLEAR at the start: the accumulator is loaded with the bias (and half an output
//                  LSB for rounding) before the products of this step are added.
//                  DO_BIAS while OUT_VALID is high: lane 0 of IN_WEIGHTS is added as bias within one
//                  clock cycle, without a multiplication.
//                  OUT_VALID is high when all started steps are accumulated, OUT_DATA is then the
//                  clamped accumulator.
// Dependencies:    MULT_SIGNED with CLK, RSTN, START_FLAG, DRDY (mult_booth_signed.v)
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH        --> Bitwidth of input data
//                  NUM_MULT        --> Number of multipliers working in parallel
//                  BITS_OVERSIZE   --> Number of bits to oversize the accumulator
//                  BITS_SCALE_BIAS --> Number of bits to scale the bias up to the accumulator (FxP)
//                  BITS_SCALE_DOUT --> Bits for right-shifting the output value (FxP)
//////////////////////////////////////////////////////////////////////////////////


module MAC_CORE_SEQ#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_MULT = 2,
    parameter integer BITS_OVERSIZE = 1,
    parameter integer BITS_SCALE_BIAS = 0,
    parameter integer BITS_SCALE_DOUT = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire DO_CLEAR,
    input wire DO_BIAS,
    input wire signed [BITWIDTH-1:0] IN_BIAS,
    input wire signed [BITWIDTH*NUM_MULT-1:0] IN_WEIGHTS,
    input wire signed [BITWIDTH*NUM_MULT-1:0] IN_DATA,
    output wire signed [BITWIDTH-1:0] OUT_DATA,
    output wire RDY,
    output wire OUT_VALID
);
    localparam integer WIDTH_MAC = 2*BITWIDTH + BITS_OVERSIZE;
    localparam [WIDTH_MAC-1:0] ROUND_HALF = (BITS_SCALE_DOUT > 0) ? (1 << (BITS_SCALE_DOUT - 1)) : 0;
    localparam signed [WIDTH_MAC-1:0] OUT_MAX = (1 << (BITWIDTH + BITS_SCALE_DOUT - 1)) - 1;
    localparam signed [WIDTH_MAC-1:0] OUT_MIN = -(1 << (BITWIDTH + BITS_SCALE_DOUT - 1));

    reg signed [WIDTH_MAC-1:0] mac_out, products_sum;
    reg busy, clear_pending;
    reg signed [BITWIDTH-1:0] bias_reg;
    wire start, done, bias_step, mult_drdy;
    wire signed [BITWIDTH-1:0] bias_src;
    wire signed [WIDTH_MAC-1:0] bias_ext, scaled_bias, load_value, weight_ext, scaled_weight;
    wire signed [WIDTH_MAC-1:0] products [0:NUM_MULT-1];
    wire [NUM_MULT-1:0] lane_drdy;
    integer k;

    assign mult_drdy = &lane_drdy;
    assign RDY = !busy || mult_drdy;
    assign OUT_VALID = !busy;
    assign start = EN && DO_CALC && RDY && !DO_BIAS;
    assign done = EN && busy && mult_drdy;
    assign bias_step = EN && DO_CALC && !busy && DO_BIAS;

    assign bias_src = (bias_step) ? IN_BIAS : bias_reg;
    assign bias_ext = {{(WIDTH_MAC-BITWIDTH){bias_src[BITWIDTH-1]}}, bias_src};
    assign scaled_bias = bias_ext <<< BITS_SCALE_BIAS;
    assign load_value = scaled_bias + ROUND_HALF;
    assign weight_ext = {{(WIDTH_MAC-BITWIDTH){IN_WEIGHTS[BITWIDTH-1]}}, IN_WEIGHTS[BITWIDTH-1:0]};
    assign scaled_weight = weight_ext <<< BITS_SCALE_BIAS;

    genvar lane;
    generate
        for (lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            wire signed [2*BITWIDTH-1:0] product;

            MULT_SIGNED#(
                .BITWIDTH(BITWIDTH)
            ) MULT_UNIT (
                .CLK(CLK_SYS),
                .RSTN(RSTN),
                .START_FLAG(start),
                .A(IN_WEIGHTS[lane*BITWIDTH +: BITWIDTH]),
                .B(IN_DATA[lane*BITWIDTH +: BITWIDTH]),
                .DRDY(lane_drdy[lane]),
                .Q(product)
            );

            if (BITS_OVERSIZE > 0) begin : g_extend
                assign products[lane] = {{(WIDTH_MAC-2*BITWIDTH){product[2*BITWIDTH-1]}}, product};
            end else begin : g_same
                assign products[lane] = product;
            end
        end
    endgenerate

    always @(*) begin
        products_sum = {WIDTH_MAC{1'b0}};
        for (k = 0; k < NUM_MULT; k = k + 1) begin
            products_sum = products_sum + products[k];
        end
    end

    assign OUT_DATA = (mac_out > OUT_MAX) ? {1'b0, {(BITWIDTH-1){1'b1}}} :
                      ((mac_out < OUT_MIN) ? {1'b1, {(BITWIDTH-1){1'b0}}} : mac_out[BITS_SCALE_DOUT +: BITWIDTH]);

    always @(posedge CLK_SYS) begin
        if (!RSTN) begin
            mac_out <= {WIDTH_MAC{1'b0}};
            busy <= 1'b0;
            clear_pending <= 1'b0;
            bias_reg <= {BITWIDTH{1'b0}};
        end else begin
            if (bias_step) begin
                mac_out <= ((DO_CLEAR) ? load_value : mac_out) + scaled_weight;
            end else if (done) begin
                mac_out <= ((clear_pending) ? load_value : mac_out) + products_sum;
            end

            if (start) begin
                busy <= 1'b1;
                clear_pending <= DO_CLEAR;
                bias_reg <= (DO_CLEAR) ? IN_BIAS : bias_reg;
            end else if (done) begin
                busy <= 1'b0;
                clear_pending <= 1'b0;
            end
        end
    end
endmodule
