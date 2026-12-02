//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     02.12.2026, 16:42:12
// Last Change:     04.12.2026, 15:10:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Multilayer perceptron with one MAC unit for all layers and the parameters in a BRAM
//                  (only inference)
// Target Devices:  FPGA
// Tool Versions:   1v0
// Processing:      The rising edge of DO_CALC starts a run. All layers are computed one after the
//                  other with NUM_MULT multipliers. For each neuron:
//                  acc = (bias << FRAC_WIDTH) + sum(x * w), wrapping in ACC_WIDTH bits
//                  y   = acc >> FRAC_WIDTH, rounded towards zero, saturated if the sign
//                        changes, then the activation if LAYER_ACT is set for the layer
//                  A run takes 1 + sum over the layers of DIM_OUT * (ceil(DIM_IN /
//                  NUM_MULT) + 2) cycles. DATA_IN has to be stable during a run, the first
//                  layer reads it directly. The outputs of the hidden layers are kept in one buffer
//                  (two layers) or two alternating buffers (three or more layers) with MAX_HIDDEN
//                  values each, the last layer writes DATA_OUT.
//                  DATA_VALID is low while EN is low. EN low during a run aborts it,
//                  DATA_VALID stays low until the next complete run.
//                  After reset, DATA_VALID stays low until the first complete run.
//                  NEXT_RDY is the MOD_RDY of the following layer. MOD_RDY is only high if this layer
//                  and all following layers are ready, so the layers are chained without logic in between.
//                  DO_CALC must not depend combinationally on MOD_RDY.
//                  Same interface and number of cycles as MLP_ENGINE_ARRAY. The parameters are in a
//                  dual port BRAM with one value per address and one cycle read latency, so the
//                  address is applied one cycle before the value is needed. Port A feeds the bias
//                  and the first multiplier, port B the second one (if NUM_MULT = 2), so NUM_MULT is
//                  limited to 2.
//                  While idle port B is used from outside to overwrite parameters: while no run is
//                  running or starting, PARAM_DIN is written to the address PARAM_ADR with
//                  PARAM_WE on each posedge (also with EN low). Tie PARAM_WE to zero if unused.
// Dependencies:    MULT_SIGNED (multipliers plugin, DSP or LUT), precomputed scalar
//                  function of the act_func plugin as activation, BRAM_DUAL of the bram plugin
//                  for bias and weights
//
// State: 	        Not tested!
// Improvements:    None
//
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY).
//                  LAYER_DIMS, LAYER_OFFSETS, LAYER_ACT: element 0 at the LSB.
//                  The memory holds for each layer the bias, then the weights row by row.
//
// Parameters:      BITWIDTH        --> Bitwidth of data, weights and bias
//                  FRAC_WIDTH      --> Fraction bits of data, weights and bias
//                  ACC_WIDTH       --> Bitwidth of the accumulator, which wraps around
//                  NUM_MULT        --> Number of multipliers (1 or 2)
//                  NUM_LAYERS      --> Number of linear layers
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values
//                  MAX_DIM         --> Largest number of values of all layers
//                  MAX_HIDDEN      --> Largest number of outputs of all layers except the last one
//                                      (1 if there is only one layer)
//                  NUM_PARAMS      --> Number of values in the memory
//                  BRAM_PATH       --> File with the content of the BRAM (if "" not initialized). A relative
//                                      path counts from the working directory of the tool
// Localparams:     LAYER_DIMS      --> Number of values before and after each layer (BITS_DIM bit each)
//                  LAYER_OFFSETS   --> Start of the parameters of each layer in the memory (BITS_ADR bit
//                                      each)
//                  LAYER_ACT       --> One bit per layer: apply the activation to its outputs
//////////////////////////////////////////////////////////////////////////////////


module MLP_ENGINE_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer FRAC_WIDTH = 5,
    parameter integer ACC_WIDTH = 16,
    parameter integer NUM_MULT = 2,
    parameter integer NUM_LAYERS = 1,
    parameter integer SIZE_INPUT = 6,
    parameter integer SIZE_OUTPUT = 3,
    parameter integer MAX_DIM = 6,
    parameter integer MAX_HIDDEN = 1,
    parameter integer NUM_PARAMS = 21,
    parameter BRAM_PATH = ""
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [SIZE_INPUT*BITWIDTH-1:0] DATA_IN,
    output reg signed [SIZE_OUTPUT*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [((NUM_PARAMS > 1) ? $clog2(NUM_PARAMS) : 1)-1:0] PARAM_ADR,
    input wire [BITWIDTH-1:0] PARAM_DIN
);
    localparam integer BITS_DIM = $clog2(MAX_DIM + NUM_MULT + 1);
    localparam integer BITS_IN = (SIZE_INPUT > 1) ? $clog2(SIZE_INPUT) : 1;
    localparam integer BITS_HID = (MAX_HIDDEN > 1) ? $clog2(MAX_HIDDEN) : 1;
    localparam integer NUM_BUF = (NUM_LAYERS > 2) ? 2 : 1;
    localparam integer BITS_LAYER = (NUM_LAYERS > 1) ? $clog2(NUM_LAYERS) : 1;
    localparam integer BITS_ADR = (NUM_PARAMS > 1) ? $clog2(NUM_PARAMS) : 1;
    localparam [(NUM_LAYERS+1)*BITS_DIM-1:0] LAYER_DIMS = { 4'd3, 4'd6 };
    localparam [NUM_LAYERS*BITS_ADR-1:0] LAYER_OFFSETS = { 5'd0 };
    localparam [NUM_LAYERS-1:0] LAYER_ACT = { 1'd0 };
    localparam integer NUM_LAST_LAYER = NUM_LAYERS - 1;
    localparam [BITS_DIM-1:0] STEP = NUM_MULT[BITS_DIM-1:0];
    localparam [BITS_LAYER-1:0] LAST_LAYER = NUM_LAST_LAYER[BITS_LAYER-1:0];
    localparam signed [BITWIDTH-1:0] Y_MAX = {1'b0, {(BITWIDTH-1){1'b1}}};
    localparam signed [BITWIDTH-1:0] Y_MIN = {1'b1, {(BITWIDTH-1){1'b0}}};
    localparam [1:0] S_INIT = 2'd0, S_BIAS = 2'd1, S_MAC = 2'd2, S_WRITE = 2'd3;

    reg calc_delay, calc_start, busy, has_result, sel;
    wire rdy_own, start_ok, start_trigger;
    reg [1:0] state;
    reg [BITS_LAYER-1:0] layer;
    reg [BITS_DIM-1:0] neuron, idx;
    reg signed [ACC_WIDTH-1:0] acc, acc_next;
    wire signed [BITWIDTH-1:0] data_in_vals [0:SIZE_INPUT-1];
    wire signed [BITWIDTH-1:0] buf_vals [0:NUM_MULT-1];
    wire [BITS_DIM-1:0] dims_in [0:NUM_LAYERS-1];
    wire [BITS_DIM-1:0] dims_out [0:NUM_LAYERS-1];
    wire [BITS_ADR-1:0] offsets [0:NUM_LAYERS-1];
    wire [BITS_ADR-1:0] offsets_next [0:NUM_LAYERS-1];
    wire [BITS_DIM-1:0] dim_in, dim_out;
    wire [BITS_ADR-1:0] offset, offset_next, adr_next, adr_lane;
    wire [BITWIDTH-1:0] dout_a, dout_b;
    wire first_layer, last_layer, last_neuron, last_group, frac_nz, acc_pos, acc_neg, y_pos, write_params;
    wire [NUM_MULT*BITWIDTH-1:0] rom_dout;
    wire signed [BITWIDTH-1:0] bias, y_trunc, y_round, y_cut, y_act, y_out;
    wire signed [ACC_WIDTH-1:0] bias_acc;
    wire signed [ACC_WIDTH-1:0] products [0:NUM_MULT-1];
    integer i, k;

    genvar g;
    generate
        for(g = 0; g < NUM_LAYERS; g = g + 1) begin : g_layer
            assign dims_in[g] = LAYER_DIMS[g*BITS_DIM +: BITS_DIM];
            assign dims_out[g] = LAYER_DIMS[(g+1)*BITS_DIM +: BITS_DIM];
            assign offsets[g] = LAYER_OFFSETS[g*BITS_ADR +: BITS_ADR];
            if (g == NUM_LAYERS - 1) begin : g_last
                assign offsets_next[g] = {BITS_ADR{1'b0}};
            end else begin : g_next
                assign offsets_next[g] = LAYER_OFFSETS[(g+1)*BITS_ADR +: BITS_ADR];
            end
        end
    endgenerate

    assign rdy_own = !busy;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign start_trigger = EN && DO_CALC && !calc_delay && start_ok;
    assign DATA_VALID = EN && has_result;
    assign dim_in = dims_in[layer];
    assign dim_out = dims_out[layer];
    assign offset = offsets[layer];
    assign offset_next = offsets_next[layer];
    assign first_layer = ~|layer;

    generate
        for(g = 0; g < SIZE_INPUT; g = g + 1) begin : g_data_in
            assign data_in_vals[g] = DATA_IN[(SIZE_INPUT-1-g)*BITWIDTH +: BITWIDTH];
        end
    endgenerate

    generate
        if (NUM_LAYERS > 1) begin : g_buffer
            localparam integer BITS_BUF = BITS_HID + NUM_BUF - 1;
            reg signed [BITWIDTH-1:0] buffer [0:(1 << BITS_BUF)-1];
            wire [BITS_BUF-1:0] wr_adr;
            wire buf_we;
            assign buf_we = EN && busy && (state == S_WRITE) && !last_layer;
            if (NUM_BUF == 2) begin : g_two_buffers
                assign wr_adr = {!sel, neuron[BITS_HID-1:0]};
            end else begin : g_one_buffer
                assign wr_adr = neuron[BITS_HID-1:0];
            end

            always@(posedge CLK_SYS) begin
                if(buf_we) begin
                    buffer[wr_adr] <= y_out;
                end
            end

            for(g = 0; g < NUM_MULT; g = g + 1) begin : g_read
                localparam [BITS_HID-1:0] LANE = g;
                wire [BITS_HID-1:0] pos;
                wire [BITS_BUF-1:0] rd_adr;
                assign pos = idx[BITS_HID-1:0] + LANE;
                if (NUM_BUF == 2) begin : g_two_buffers
                    assign rd_adr = {sel, pos};
                end else begin : g_one_buffer
                    assign rd_adr = pos;
                end
                assign buf_vals[g] = buffer[rd_adr];
            end
        end else begin : g_no_buffer
            for(g = 0; g < NUM_MULT; g = g + 1) begin : g_read
                assign buf_vals[g] = {BITWIDTH{1'b0}};
            end
        end
    endgenerate
    assign last_layer = (layer == LAST_LAYER);
    assign last_neuron = (neuron == dim_out - 1'b1);
    assign last_group = (idx + STEP >= dim_in);
    assign adr_next = (state == S_INIT) ? offsets[0] :
                      (state == S_BIAS) ? offset + dim_out + neuron * dim_in :
                      (state == S_MAC) ? offset + dim_out + neuron * dim_in + idx + STEP :
                      (!last_neuron) ? offset + neuron + 1'b1 : offset_next;
    assign adr_lane = (write_params) ? PARAM_ADR : adr_next + 1'b1;
    assign write_params = !busy && !calc_start && PARAM_WE;
    assign bias = rom_dout[NUM_MULT*BITWIDTH-1 -: BITWIDTH];

    generate
        if (NUM_MULT == 1) begin : g_one_multiplier
            assign rom_dout = dout_a;
        end else begin : g_two_multipliers
            assign rom_dout = {dout_a, dout_b};
        end
    endgenerate

    BRAM_DUAL#(
        .BITWIDTH(BITWIDTH),
        .RAMWIDTH(NUM_PARAMS),
        .DATAFILE(BRAM_PATH)
    ) PARAM_MEM (
        .CLK_RAM(CLK_SYS),
        .EN(EN || write_params),
        .WE_A(1'b0),
        .WE_B(write_params),
        .ADR_A(adr_next),
        .ADR_B(adr_lane),
        .DIN_A({BITWIDTH{1'b0}}),
        .DIN_B(PARAM_DIN),
        .DOUT_A(dout_a),
        .DOUT_B(dout_b)
    );

    genvar lane;
    generate
        for(lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            localparam [BITS_DIM-1:0] LANE = lane;
            wire [BITS_DIM-1:0] pos;
            wire valid;
            wire signed [BITWIDTH-1:0] x_val, w_val;
            wire signed [2*BITWIDTH-1:0] product;
            assign pos = idx + LANE;
            assign valid = (pos < dim_in);
            assign x_val = (!valid) ? {BITWIDTH{1'b0}} : ((first_layer) ? data_in_vals[pos[BITS_IN-1:0]] : buf_vals[lane]);
            assign w_val = (!valid) ? {BITWIDTH{1'b0}} : rom_dout[(NUM_MULT-1-lane)*BITWIDTH +: BITWIDTH];

            MULT_SIGNED#(
                .BITWIDTH(BITWIDTH)
            ) MULT_UNIT (
                .A(x_val),
                .B(w_val),
                .Q(product)
            );

            if (ACC_WIDTH > 2*BITWIDTH) begin : g_extend
                assign products[lane] = {{(ACC_WIDTH-2*BITWIDTH){product[2*BITWIDTH-1]}}, product};
            end else begin : g_wrap
                assign products[lane] = product[ACC_WIDTH-1:0];
            end
        end
    endgenerate

    always@(*) begin
        acc_next = acc;
        for(k = 0; k < NUM_MULT; k = k + 1) begin
            acc_next = acc_next + products[k];
        end
    end

    generate
        if (FRAC_WIDTH > 0) begin : g_frac
            assign frac_nz = |acc[FRAC_WIDTH-1:0];
            assign bias_acc = {{(ACC_WIDTH-BITWIDTH-FRAC_WIDTH){bias[BITWIDTH-1]}}, bias, {FRAC_WIDTH{1'b0}}};
        end else begin : g_no_frac
            assign frac_nz = 1'b0;
            if (ACC_WIDTH > BITWIDTH) begin : g_extend_bias
                assign bias_acc = {{(ACC_WIDTH-BITWIDTH){bias[BITWIDTH-1]}}, bias};
            end else begin : g_bias
                assign bias_acc = bias;
            end
        end
    endgenerate

    assign acc_neg = acc[ACC_WIDTH-1];
    assign acc_pos = !acc[ACC_WIDTH-1] && |acc;
    assign y_trunc = acc[FRAC_WIDTH +: BITWIDTH];
    assign y_round = (y_trunc[BITWIDTH-1] && frac_nz) ? y_trunc + 1'b1 : y_trunc;
    assign y_pos = !y_round[BITWIDTH-1] && |y_round;
    assign y_cut = (acc_pos && y_round[BITWIDTH-1]) ? Y_MAX : ((acc_neg && y_pos) ? Y_MIN : y_round);
    assign y_out = (LAYER_ACT[layer]) ? y_act : y_cut;

    ACT_PRECOMPUTED_SCALAR#(
        .BITWIDTH_IN(BITWIDTH),
        .BITWIDTH_OUT(BITWIDTH),
        .NUM_INPUTS(1)
    ) ACT_UNIT (
        .A(y_cut),
        .Q(y_act)
    );

    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            calc_delay <= 1'd1;
            calc_start <= 1'd0;
            busy <= 1'd0;
            has_result <= 1'd0;
            sel <= 1'd0;
            state <= S_INIT;
            layer <= 'd0;
            neuron <= 'd0;
            idx <= 'd0;
            acc <= 'd0;
            DATA_OUT <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= start_trigger;
            if(start_trigger) begin
                has_result <= 1'd0;
            end

            if(EN && busy) begin
                case(state)
                    S_INIT: begin
                        sel <= 1'd1;
                        layer <= 'd0;
                        neuron <= 'd0;
                        state <= S_BIAS;
                    end
                    S_BIAS: begin
                        acc <= bias_acc;
                        idx <= 'd0;
                        state <= S_MAC;
                    end
                    S_MAC: begin
                        acc <= acc_next;
                        idx <= idx + STEP;
                        state <= (last_group) ? S_WRITE : S_MAC;
                    end
                    S_WRITE: begin
                        if(last_layer) begin
                            for(i = 0; i < SIZE_OUTPUT; i = i + 1) begin
                                if(neuron == i[BITS_DIM-1:0]) begin
                                    DATA_OUT[(SIZE_OUTPUT-1-i)*BITWIDTH +: BITWIDTH] <= y_out;
                                end
                            end
                        end
                        if(!last_neuron) begin
                            neuron <= neuron + 1'b1;
                            state <= S_BIAS;
                        end else if(!last_layer) begin
                            neuron <= 'd0;
                            layer <= layer + 1'b1;
                            sel <= !sel;
                            state <= S_BIAS;
                        end else begin
                            busy <= 1'd0;
                            has_result <= 1'd1;
                            state <= S_INIT;
                        end
                    end
                endcase
            end else begin
                busy <= EN && !busy && calc_start;
                state <= S_INIT;
            end
        end
    end
endmodule
