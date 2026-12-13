//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     02.12.2026, 16:42:12
// Last Change:     13.12.2026, 11:00:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Multilayer perceptron with one MAC unit for all layers and the parameters in a BRAM
//                  (only inference)
// Target Devices:  FPGA
// Tool Versions:   2v1
// Processing:      Same as MLP_ENGINE_ARRAY. Weights and bias in a dual port BRAM, the PARAM_* ports write them while idle.
// Dependencies:    MAC_CORE (mac plugin) with MULT_SIGNED (multipliers plugin, DSP or LUT), precomputed scalar
//                  function of the act_func plugin as activation, BRAM_DUAL of the bram plugin
//
// State: 	        Not tested!
// Improvements:    None
//
// Data ordering:   Element 0 is placed at the MSB (same as in LINEAR_ARRAY).
//                  The input values are read by address like the input of a layer: ADR_IN holds NUM_MULT addresses of
//                  $clog2(SIZE_INPUT + 1) bits (lane l: slice SIZE_INPUT-1-pos, i.e. element pos), DATA_IN the NUM_MULT values
//                  of these addresses (combinational read), so there is no input vector.
//                  The results are read by address as in a network of Sequential: ADR_OUT holds NUM_READ_OUT addresses
//                  of $clog2(SIZE_OUTPUT + 1) bits, DATA_OUT the NUM_READ_OUT results (combinational read, valid with
//                  DATA_VALID). Output neuron n is at the address SIZE_OUTPUT - 1 - n, with NUM_READ_OUT = SIZE_OUTPUT and
//                  ADR_OUT[k] = k DATA_OUT is the vector of all results with neuron 0 at the MSB.
//                  LAYER_DIMS, LAYER_OFFSETS, LAYER_ACT: element 0 at the LSB.
//                  One memory word has NUM_MULT * BITWIDTH bits, lane l uses bits [l*BITWIDTH +: BITWIDTH].
//                  Address 0 ... NUM_WORDS - 1: the weights, NUM_MULT per word: the weights of a neuron (row)
//                  are padded with zeros to a multiple of NUM_MULT, the rows follow each other, layer after layer.
//                  Address NUM_WORDS + n: bias of neuron n (all neurons layer by layer, lowest BITWIDTH bits).
//                  Lane l of the multipliers only needs the inputs l, l+NUM_MULT, ... (first layer) and the
//                  hidden values with the same index modulo NUM_MULT (own memory per lane).
//
// Parameters:      BITWIDTH        --> Bitwidth of data, weights and bias
//                  FRAC_WIDTH      --> Fraction bits of data, weights and bias
//                  ACC_WIDTH       --> Bitwidth of the accumulator, which wraps around (at least 2 * BITWIDTH,
//                                      BITS_OVERSIZE of MAC_CORE is ACC_WIDTH - 2 * BITWIDTH)
//                  NUM_MULT        --> Number of multipliers
//                  NUM_LAYERS      --> Number of linear layers
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values
//                  MAX_DIM         --> Largest number of values of all layers
//                  MAX_HIDDEN      --> Largest number of outputs of all layers except the last one
//                                      (1 if there is only one layer)
//                  NUM_READ_OUT        --> Number of results which are read per cycle with ADR_OUT (SIZE_OUTPUT: all results as one vector)
//                  NUM_BIAS        --> Number of bias values
//                  NUM_WORDS       --> Number of weight words (NUM_MULT weights each)
//                  BRAM_PATH       --> File with the content of the BRAM (if "" not initialized). A relative
//                                      path counts from the working directory of the tool
// Localparams:     LAYER_DIMS      --> Number of values before and after each layer (BITS_DIM bit each)
//                  LAYER_ACT       --> One bit per layer: apply the activation to its outputs
//////////////////////////////////////////////////////////////////////////////////


module MLP_ENGINE_BRAM#(
    parameter integer BITWIDTH = 8,
    parameter integer FRAC_WIDTH = 5,
    parameter integer ACC_WIDTH = 16,
    parameter integer NUM_MULT = 4,
    parameter integer NUM_LAYERS = 1,
    parameter integer SIZE_INPUT = 6,
    parameter integer SIZE_OUTPUT = 3,
    parameter integer MAX_DIM = 6,
    parameter integer MAX_HIDDEN = 1,
    parameter integer NUM_READ_OUT = 1,
    parameter integer NUM_BIAS = 3,
    parameter integer NUM_WORDS = 6,
    parameter BRAM_PATH = ""
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [NUM_MULT*$clog2(SIZE_INPUT + 1)-1:0] ADR_IN,
    input wire signed [NUM_MULT*BITWIDTH-1:0] DATA_IN,
    input wire [NUM_READ_OUT*$clog2(SIZE_OUTPUT + 1)-1:0] ADR_OUT,
    output wire signed [NUM_READ_OUT*BITWIDTH-1:0] DATA_OUT,
    output wire DATA_VALID,
    input wire PARAM_WE,
    input wire [(((NUM_WORDS + NUM_BIAS) > 1) ? $clog2(NUM_WORDS + NUM_BIAS) : 1)-1:0] PARAM_ADR,
    input wire [NUM_MULT*BITWIDTH-1:0] PARAM_DIN
);
    localparam integer BITS_DIM = $clog2(MAX_DIM + NUM_MULT + 1);
    // Groups of NUM_MULT values (words) of the input vector and of a hidden layer
    localparam integer BITS_ADR_IN = $clog2(SIZE_INPUT + 1);
    localparam integer NUM_GHID = (MAX_HIDDEN + NUM_MULT - 1) / NUM_MULT;
    localparam integer BITS_GHID = (NUM_GHID > 1) ? $clog2(NUM_GHID) : 1;
    localparam integer NUM_BUF = (NUM_LAYERS > 2) ? 2 : 1;
    localparam integer BITS_LAYER = (NUM_LAYERS > 1) ? $clog2(NUM_LAYERS) : 1;
    localparam integer RAM_DEPTH = NUM_WORDS + NUM_BIAS;
    localparam integer ADR_WIDTH = (RAM_DEPTH > 1) ? $clog2(RAM_DEPTH) : 1;
    localparam integer BITS_WADR = (NUM_WORDS > 1) ? $clog2(NUM_WORDS + 1) : 1;
    localparam integer BITS_BADR = (NUM_BIAS > 1) ? $clog2(NUM_BIAS + 1) : 1;
    localparam [(NUM_LAYERS+1)*BITS_DIM-1:0] LAYER_DIMS = { 4'd3, 4'd6 };
    localparam [NUM_LAYERS-1:0] LAYER_ACT = { 1'd0 };
    localparam integer NUM_LAST_LAYER = NUM_LAYERS - 1;
    localparam [BITS_DIM-1:0] STEP = NUM_MULT[BITS_DIM-1:0];
    localparam [BITS_LAYER-1:0] LAST_LAYER = NUM_LAST_LAYER[BITS_LAYER-1:0];
    localparam integer BITS_OVERSIZE = ACC_WIDTH - 2*BITWIDTH;
    localparam [1:0] S_INIT = 2'd0, S_MAC = 2'd1, S_DRAIN = 2'd2, S_WRITE = 2'd3;

    reg calc_delay, calc_start, busy, has_result, sel;
    wire rdy_own, start_ok, start_trigger;
    reg [1:0] state;
    reg [BITS_LAYER-1:0] layer;
    reg [BITS_DIM-1:0] neuron, idx, grp;
    reg [BITS_WADR-1:0] wadr, wadr_next;
    reg [BITS_BADR-1:0] badr, badr_next;
    wire write_params;
    wire [ADR_WIDTH-1:0] adr_a, adr_b;
    wire [NUM_MULT*BITWIDTH-1:0] dout_b;
    wire signed [BITWIDTH-1:0] buf_vals [0:NUM_MULT-1];
    wire [BITS_DIM-1:0] dims_in [0:NUM_LAYERS-1];
    wire [BITS_DIM-1:0] dims_out [0:NUM_LAYERS-1];
    wire [BITS_DIM-1:0] dim_in, dim_out;
    wire first_layer, last_layer, last_neuron, last_group;
    wire [NUM_MULT*BITWIDTH-1:0] rom_dout;
    wire signed [BITWIDTH-1:0] bias, y_cut, y_act, y_out;
    reg signed [BITWIDTH-1:0] bias_q;
    reg clear_q;
    reg [BITS_DIM-1:0] clear_neuron;
    wire mac_calc, mac_clear, pending_write, do_write;
    wire [BITS_DIM-1:0] wr_neuron, wr_lane, wr_grp;
    wire [NUM_MULT*BITWIDTH-1:0] mac_data, mac_weights;
    localparam integer BITS_RD_PORT = $clog2(SIZE_OUTPUT + 1);
    reg signed [BITWIDTH-1:0] result [0:SIZE_OUTPUT-1];
    wire [BITS_RD_PORT-1:0] wr_result;

    genvar g;
    generate
        for(g = 0; g < NUM_LAYERS; g = g + 1) begin : g_layer
            assign dims_in[g] = LAYER_DIMS[g*BITS_DIM +: BITS_DIM];
            assign dims_out[g] = LAYER_DIMS[(g+1)*BITS_DIM +: BITS_DIM];
        end
    endgenerate

    assign rdy_own = !busy;
    assign start_ok = rdy_own && NEXT_RDY;
    assign MOD_RDY = start_ok && !calc_start && !(EN && DO_CALC && !calc_delay);
    assign start_trigger = EN && DO_CALC && !calc_delay && start_ok;
    assign DATA_VALID = EN && has_result;
    assign dim_in = dims_in[layer];
    assign dim_out = dims_out[layer];
    assign first_layer = ~|layer;

    // The output of neuron n of a hidden layer is kept in the memory of lane n % NUM_MULT at the
    // address n / NUM_MULT, so each lane has only one read port
    assign wr_lane = wr_neuron % NUM_MULT;
    assign wr_grp = wr_neuron / NUM_MULT;

    generate
        if (NUM_LAYERS > 1) begin : g_buffer
            localparam integer BITS_BUF = BITS_GHID + NUM_BUF - 1;
            wire [BITS_BUF-1:0] wr_adr, rd_adr;
            wire buf_we;
            assign buf_we = EN && busy && do_write && !last_layer;
            if (NUM_BUF == 2) begin : g_two_buffers
                assign wr_adr = {!sel, wr_grp[BITS_GHID-1:0]};
                assign rd_adr = {sel, grp[BITS_GHID-1:0]};
            end else begin : g_one_buffer
                assign wr_adr = wr_grp[BITS_GHID-1:0];
                assign rd_adr = grp[BITS_GHID-1:0];
            end

            for(g = 0; g < NUM_MULT; g = g + 1) begin : g_lane_buffer
                reg signed [BITWIDTH-1:0] buffer [0:(1 << BITS_BUF)-1];
                always@(posedge CLK_SYS) begin
                    if(buf_we && (wr_lane == g)) begin
                        buffer[wr_adr] <= y_out;
                    end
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

    assign write_params = !busy && !calc_start && PARAM_WE;

    always@(*) begin
        wadr_next = wadr;
        badr_next = badr;
        if(EN && busy) begin
            if(state == S_INIT) begin
                wadr_next = 'd0;
                badr_next = 'd0;
            end else if(state == S_MAC) begin
                wadr_next = wadr + 1'b1;
                if(idx == 'd0) begin
                    badr_next = badr + 1'b1;
                end
            end
        end
    end

    assign adr_a = wadr_next;
    assign adr_b = write_params ? PARAM_ADR : (NUM_WORDS + badr_next);
    assign bias = dout_b[BITWIDTH-1:0];

    BRAM_DUAL#(
        .BITWIDTH(NUM_MULT*BITWIDTH),
        .RAMWIDTH(RAM_DEPTH),
        .DATAFILE(BRAM_PATH)
    ) PARAM_MEM (
        .CLK_RAM(CLK_SYS),
        .EN(EN || write_params),
        .WE_A(1'b0),
        .WE_B(write_params),
        .ADR_A(adr_a),
        .ADR_B(adr_b),
        .DIN_A({NUM_MULT*BITWIDTH{1'b0}}),
        .DIN_B(PARAM_DIN),
        .DOUT_A(rom_dout),
        .DOUT_B(dout_b)
    );

    genvar lane;
    generate
        for(lane = 0; lane < NUM_MULT; lane = lane + 1) begin : g_lane
            localparam [BITS_DIM-1:0] LANE = lane;
            wire [BITS_DIM-1:0] pos;
            wire valid;
            wire signed [BITWIDTH-1:0] x_val, w_val;
            assign pos = idx + LANE;
            assign valid = (pos < dim_in) && (state == S_MAC);
            assign ADR_IN[lane*BITS_ADR_IN +: BITS_ADR_IN] = SIZE_INPUT - 1 - pos;
            assign x_val = (!valid) ? {BITWIDTH{1'b0}} : ((first_layer) ? DATA_IN[lane*BITWIDTH +: BITWIDTH] : buf_vals[lane]);
            assign w_val = (!valid) ? {BITWIDTH{1'b0}} : rom_dout[lane*BITWIDTH +: BITWIDTH];

            assign mac_data[lane*BITWIDTH +: BITWIDTH] = x_val;
            assign mac_weights[lane*BITWIDTH +: BITWIDTH] = w_val;
        end
    endgenerate

    assign mac_calc = busy && (state == S_MAC || state == S_DRAIN);
    assign mac_clear = clear_q;
    assign pending_write = clear_q && (clear_neuron != 'd0);
    assign do_write = (state == S_WRITE) || pending_write;
    assign wr_neuron = (state == S_WRITE) ? neuron : clear_neuron - 1'b1;

    MAC_CORE#(
        .BITWIDTH(BITWIDTH),
        .NUM_MULT(NUM_MULT),
        .BITS_OVERSIZE(BITS_OVERSIZE),
        .BITS_SCALE_BIAS(FRAC_WIDTH),
        .BITS_SCALE_DOUT(FRAC_WIDTH)
    ) MAC_UNIT (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(mac_calc),
        .DO_CLEAR(mac_clear),
        .DO_BIAS(1'b0),
        .IN_BIAS(bias_q),
        .IN_WEIGHTS(mac_weights),
        .IN_DATA(mac_data),
        .OUT_DATA(y_cut)
    );

    assign y_out = (LAYER_ACT[layer]) ? y_act : y_cut;

    ACT_PRECOMPUTED_SCALAR#(
        .BITWIDTH_IN(BITWIDTH),
        .BITWIDTH_OUT(BITWIDTH),
        .NUM_INPUTS(1)
    ) ACT_UNIT (
        .A(y_cut),
        .Q(y_act)
    );

    // --- Results: neuron n of the last layer is the result at address SIZE_OUTPUT - 1 - n, so with the addresses
    //     0 ... SIZE_OUTPUT - 1 on ADR_OUT the vector DATA_OUT has neuron 0 at the MSB. ADR_OUT reads them
    assign wr_result = SIZE_OUTPUT - 1 - wr_neuron;

    integer idx_init;
    initial begin
        for (idx_init = 0; idx_init < SIZE_OUTPUT; idx_init = idx_init + 1) begin
            result[idx_init] = 'sd0;
        end
    end

    genvar rd;
    generate
        for (rd = 0; rd < NUM_READ_OUT; rd = rd + 1) begin : g_rd
            assign DATA_OUT[rd*BITWIDTH +: BITWIDTH] = result[ADR_OUT[rd*BITS_RD_PORT +: BITS_RD_PORT]];
        end
    endgenerate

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
            grp <= 'd0;
            clear_q <= 1'd0;
            clear_neuron <= 'd0;
            wadr <= 'd0;
            badr <= 'd0;
        end else begin
            calc_delay <= (EN) ? DO_CALC : calc_delay;
            calc_start <= start_trigger;
            wadr <= wadr_next;
            badr <= badr_next;
            if(start_trigger) begin
                has_result <= 1'd0;
            end

            if(EN && busy) begin
                if(do_write && last_layer) begin
                    result[wr_result] <= y_out;
                end
                clear_q <= (state == S_MAC) && (idx == 'd0);
                clear_neuron <= neuron;
                case(state)
                    S_INIT: begin
                        sel <= 1'd1;
                        layer <= 'd0;
                        neuron <= 'd0;
                        idx <= 'd0;
                        grp <= 'd0;
                        state <= S_MAC;
                    end
                    S_MAC: begin
                        if(idx == 'd0) begin
                            bias_q <= bias;
                        end
                        if(last_group) begin
                            idx <= 'd0;
                            grp <= 'd0;
                            if(last_neuron) begin
                                state <= S_DRAIN;
                            end else begin
                                neuron <= neuron + 1'b1;
                            end
                        end else begin
                            idx <= idx + STEP;
                            grp <= grp + 1'b1;
                        end
                    end
                    S_DRAIN: begin
                        state <= S_WRITE;
                    end
                    S_WRITE: begin
                        if(!last_layer) begin
                            neuron <= 'd0;
                            layer <= layer + 1'b1;
                            sel <= !sel;
                            state <= S_MAC;
                        end else begin
                            busy <= 1'd0;
                            has_result <= 1'd1;
                            state <= S_INIT;
                        end
                    end
                endcase
            end else begin
                busy <= EN && !busy && calc_start;
                clear_q <= 1'd0;
                state <= S_INIT;
            end
        end
    end
endmodule
