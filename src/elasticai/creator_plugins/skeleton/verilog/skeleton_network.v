//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Create Date:     05.12.2026
// Last Change:     28.12.2026
// Module Name:     SKELETON_NETWORK
// Target Devices:  FPGA
// Description:     Skeleton for operating a network (MLP engine, generated Verilog networks) in the test environment
//                  of elasticAI.hw_measurements (test_dut.v). The network is instantiated here. It reads its input
//                  values by address (ADR_IN, DATA_IN, combinational read), its output vector is buffered.
//                  Status, clock cycles, number of results, header and ID are delivered by the test environment.
// Dependencies:    The network: NETWORK_TOP is replaced by the name of its top module and the parameters are set by
//                  write_network_skeleton() (network_skeleton.py of the skeleton plugin)
//
// State:           Tested successfully (on 28.12.2026)
// Address map:     Write address i*WORDS_IN + k:   word k of input value i
//                  Read address i*WORDS_OUT + k:   word k of output value i (sign extended if OUT_SIGNED)
//                  The words have the bitwidth of the data bus (BITWIDTH_SYS), lowest word first. The words of an input
//                  value have to be written in this order, the last one stores the value. The access is level based
//                  (a write is repeated as long as the address is applied).
// Start:           TRGG_START_CALC is high for one clock cycle. The test environment ignores a start while BUSY is high.
//                  BUSY is also high as long as the network is not ready for a new run.
// Stop:            RSTN is low for one clock cycle, which resets the network. The input memory keeps its values.
// Input memory:    Value i is element i of the software model. The network reads the slice a of its input vector (element
//                  SIZE_INPUT-1-a, element 0 at the MSB), so value i is stored at the address SIZE_INPUT-1-i. The memory
//                  has an asynchronous read and one copy for each read port: distributed RAM on AMD FPGAs, registers on
//                  FPGAs without it (iCE40). The write is registered and delayed by two clock cycles, which does not
//                  matter for the frames of the host.
// ID:              SKELETON_ID is the hash of all Verilog files of the network without comments and white space
//                  (VerilogHwFunctionIdUpdater), the skeleton itself is not part of it. It is 0 as long as it is not set.
// Parameters:      BITWIDTH_SYS    --> Bitwidth of the data bus on the device
//                  BITWIDTH_ADR    --> Bitwidth of the address
// Local ones:      Properties of the network, set by write_network_skeleton()
//                  BITWIDTH_IN     --> Bitwidth of each input value
//                  BITWIDTH_OUT    --> Bitwidth of each output value
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values
//                  NUM_READ_IN     --> Number of read ports of the input memory (lanes of the first layer)
//                  OUT_SIGNED      --> Output values are signed (1) or unsigned (0)
//////////////////////////////////////////////////////////////////////////////////

module SKELETON_NETWORK#(
    parameter integer BITWIDTH_SYS = 8,
    parameter integer BITWIDTH_ADR = 14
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
    localparam integer SIZE_INPUT = 196;
    localparam integer SIZE_OUTPUT = 10;
    localparam integer NUM_READ_IN = 1;
    localparam integer OUT_SIGNED = 1;

    localparam integer WORDS_IN = (BITWIDTH_IN + BITWIDTH_SYS - 1) / BITWIDTH_SYS;
    localparam integer WORDS_OUT = (BITWIDTH_OUT + BITWIDTH_SYS - 1) / BITWIDTH_SYS;
    localparam integer NUM_IN_HEAD = (SIZE_INPUT > 4095) ? 4095 : SIZE_INPUT;
    localparam integer NUM_OUT_HEAD = (SIZE_OUTPUT > 4095) ? 4095 : SIZE_OUTPUT;
    localparam integer BITS_ADR_IN = $clog2(SIZE_INPUT + 1);
    localparam integer BITS_ADR_OUT = $clog2(SIZE_OUTPUT + 1);
    // Hash of the files of the network, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] SKELETON_ID = 64'h0000000000000000;

    assign DATA_ID = SKELETON_ID;
    assign DATA_HEAD = {4'd7, NUM_IN_HEAD[11:0], NUM_OUT_HEAD[11:0], BITWIDTH_IN[4:0], BITWIDTH_OUT[4:0]};

    wire select = RSTN && EN;
    genvar gi;

    // --- Network (in reset as long as the skeleton is not selected)
    wire net_mod_rdy, net_data_valid;
    wire [NUM_READ_IN*BITS_ADR_IN-1:0] net_adr_in;
    wire [NUM_READ_IN*BITWIDTH_IN-1:0] net_data_in;
    wire [SIZE_OUTPUT*BITS_ADR_OUT-1:0] net_adr_out;
    wire [SIZE_OUTPUT*BITWIDTH_OUT-1:0] net_data_out;

    generate
        for(gi = 0; gi < SIZE_OUTPUT; gi = gi + 1) begin : NET_ADR
            assign net_adr_out[gi*BITS_ADR_OUT+:BITS_ADR_OUT] = gi;
        end
    endgenerate

    NETWORK_TOP#(
        .NUM_READ_IN(NUM_READ_IN),
        .NUM_READ_OUT(SIZE_OUTPUT)
    ) NETWORK (
        .CLK_SYS(CLK_SYS),
        .RSTN(select),
        .EN(1'd1),
        .DO_CALC(TRGG_START_CALC),
        .MOD_RDY(net_mod_rdy),
        .NEXT_RDY(1'd1),
        .ADR_IN(net_adr_in),
        .DATA_IN(net_data_in),
        .ADR_OUT(net_adr_out),
        .DATA_OUT(net_data_out),
        .DATA_VALID(net_data_valid)
    );

    // --- Input values: the lower words are held until the last word of the value is written
    wire [BITWIDTH_ADR-1:0] in_index = ADR / WORDS_IN;
    wire [BITWIDTH_ADR-1:0] in_word = ADR % WORDS_IN;
    wire write_word = select && !RnW && (in_index < SIZE_INPUT);
    reg [WORDS_IN*BITWIDTH_SYS-1:0] in_value = 0;
    reg wr_en_q;
    reg [BITS_ADR_IN-1:0] wr_adr_q;
    always@(posedge CLK_SYS) begin
        wr_en_q <= write_word && (in_word == WORDS_IN - 1);
        wr_adr_q <= SIZE_INPUT - 1 - in_index;
        if(write_word) begin
            in_value[in_word*BITWIDTH_SYS+:BITWIDTH_SYS] <= DATA_IN;
        end
    end

    // --- Input memory, one copy for each read port
    generate
        for(gi = 0; gi < NUM_READ_IN; gi = gi + 1) begin : IN_PORT
            reg [BITWIDTH_IN-1:0] memory [0:(2**BITS_ADR_IN)-1];
            integer k;
            initial begin
                for(k = 0; k < 2**BITS_ADR_IN; k = k + 1) begin
                    memory[k] = 'd0;
                end
            end
            always@(posedge CLK_SYS) begin
                if(wr_en_q) begin
                    memory[wr_adr_q] <= in_value[BITWIDTH_IN-1:0];
                end
            end
            assign net_data_in[gi*BITWIDTH_IN+:BITWIDTH_IN] = memory[net_adr_in[gi*BITS_ADR_IN+:BITS_ADR_IN]];
        end
    endgenerate

    // --- Control lines
    reg running, done, mod_rdy_q, valid_q;
    reg [SIZE_OUTPUT*BITWIDTH_OUT-1:0] out_buffer = 0;
    // MOD_RDY of the network can depend on DO_CALC, so the registered value is used (no combinational loop)
    assign BUSY = running || !mod_rdy_q;
    assign DOWNSTREAM_READY = done;
    assign MOD_RDY = mod_rdy_q;
    always@(posedge CLK_SYS) begin
        if(!select) begin
            running <= 1'd0;
            done <= 1'd0;
            mod_rdy_q <= 1'd0;
            valid_q <= 1'd0;
        end else begin
            mod_rdy_q <= net_mod_rdy;
            valid_q <= net_data_valid;
            if(TRGG_START_CALC) begin
                running <= 1'd1;
                done <= 1'd0;
            end else if(running && net_data_valid && !valid_q) begin
                // Rising edge, because DATA_VALID is still high from the last run directly behind the start
                running <= 1'd0;
                done <= 1'd1;
                out_buffer <= net_data_out;
            end
        end
    end

    // --- Read data (value of the address which is applied, the middleware handles the timing)
    wire [BITWIDTH_ADR-1:0] out_index = ADR / WORDS_OUT;
    wire [BITWIDTH_ADR-1:0] out_word = ADR % WORDS_OUT;
    wire [BITWIDTH_OUT-1:0] out_values [0:SIZE_OUTPUT-1];
    generate
        for(gi = 0; gi < SIZE_OUTPUT; gi = gi + 1) begin : OUT_VALUES
            assign out_values[gi] = out_buffer[(SIZE_OUTPUT-1-gi)*BITWIDTH_OUT+:BITWIDTH_OUT];
        end
    endgenerate
    wire [BITWIDTH_OUT-1:0] out_value = (out_index < SIZE_OUTPUT) ? out_values[out_index] : {BITWIDTH_OUT{1'd0}};
    wire out_sign = (OUT_SIGNED != 0) && out_value[BITWIDTH_OUT-1];
    wire [WORDS_OUT*BITWIDTH_SYS:0] out_extended = $signed({out_sign, out_value});
    assign DATA_OUT = out_extended[out_word*BITWIDTH_SYS+:BITWIDTH_SYS];
endmodule
