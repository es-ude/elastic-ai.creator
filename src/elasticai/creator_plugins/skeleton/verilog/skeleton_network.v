//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Create Date:     05.12.2026
// Last Change:     14.12.2026, 09:50:00
// Module Name:     SKELETON_NETWORK
// Target Devices:  FPGA
// Description:     Skeleton for testing a network with a read port for the input values and a parallel
//                  output vector (MLP engine, generated Verilog networks) with the SPI protocol of the test
//                  environment (24 bit frame: 2 bit command + 14 bit address + 8 bit data).
//                  The data bus of the protocol has only one byte, so the input values are written
//                  one by one into a memory and the output values are read one by one out of a buffer.
//                  Each value has its own address, so no pointer register is needed.
//                  The skeleton takes the role of the producer for the first layer of the network: the network
//                  reads the input memory by address (NET_ADR_IN, NET_DATA_IN, combinational read like ADR_OUT
//                  and DATA_OUT of a layer), one read port for each lane of the first layer.
// Dependencies:    None
//
// Address map (ADR, the upper two bits select the area, the lower ADR_WIDTH-2 bits are the index).
// The access is level based like in the other skeletons (a write is repeated as long as the address is
// applied, so it is not allowed to have side effects):
//   Area 0 (0x0000)  registers
//     0  STATUS     R    Bit 0: network is running, bit 1: result is valid (output buffer),
//                        bit 2: network is ready for a new run
//     1  CYCLES_L   R    Lower byte of the number of clock cycles of the last run
//     2  CYCLES_H   R    Upper byte of the number of clock cycles of the last run
//     3  SIZE_IN_L  R    Number of input values (lower byte)
//     4  SIZE_IN_H  R    Number of input values (upper byte)
//     5  SIZE_OUT_L R    Number of output values (lower byte)
//     6  SIZE_OUT_H R    Number of output values (upper byte)
//     7  HASH_0     R    Hash of the Verilog files of the network (64 bit), byte 0 is bits 63 to 56 (the order of
//     ...                 the hex digits of the hash)
//    14  HASH_7     R    Byte 7 of the hash, bits 7 to 0
//   Area 1 (0x1000 + i)  W  Input value i (BITWIDTH_IN bit, lower bits of the byte)
//   Area 2 (0x2000 + i)  R  Output value i (BITWIDTH_OUT bit, sign extended to the byte)
// Start of a run: TRGG_START_CALC (the "do test" command of the test environment) while the network was
// ready in the clock cycle before (MOD_RDY registered); otherwise the command is ignored. The clock cycles are counted from the cycle of the start pulse to the cycle with DATA_VALID
// of the network (like clock_cycles() in examples/mnist_table.py). DATA_VALID of the skeleton (RDY) is
// high if a result is available and no run is active.
// Address i of the SPI is element i of the software model. The network reads the slice a of its input vector
// (element SIZE_INPUT-1-a, element 0 at the MSB), so the value of the SPI address i is stored in the memory
// at the address SIZE_INPUT-1-i. The memory is built from distributed RAM (asynchronous read, one copy for each
// read port). The write is registered (enable, address, data) and delayed by two clock cycles, which does not
// matter, because the frames of the SPI are far apart.
// Network hash:    The localparam NETWORK_HASH is set by VerilogHwFunctionIdUpdater (hw_function_id.py of the skeleton
//                  plugin) after the files of the network are generated: it is the hash of all Verilog files of the network
//                  without comments and white space (calculate_verilog_hash), the skeleton itself is not part of it.
//                  It is 0 as long as it is not set. So the design which runs on the device can be identified by
//                  reading the registers HASH_0 to HASH_7.
// Parameters:      BITWIDTH_IN     --> Bitwidth of each input value (<= BITWIDTH_SYS)
//                  BITWIDTH_OUT    --> Bitwidth of each output value (<= BITWIDTH_SYS)
//                  SIZE_INPUT      --> Number of input values (<= 2**(ADR_WIDTH-2))
//                  NUM_READ_IN     --> Number of read ports of the input memory (lanes of the first layer)
//                  SIZE_OUTPUT     --> Number of output values (<= 2**(ADR_WIDTH-2))
//                  BITWIDTH_SYS    --> Bitwidth of the data bus on the device
//                  BITWIDTH_HEAD   --> Bitwidth of the metadata (skeleton properties)
//                  ADR_WIDTH       --> Bitwidth of the address range (>= 6)
//////////////////////////////////////////////////////////////////////////////////

module SKELETON_NETWORK#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer SIZE_INPUT = 196,
    parameter integer SIZE_OUTPUT = 10,
    parameter integer NUM_READ_IN = 1,
    parameter integer BITWIDTH_SYS = 8,
    parameter integer BITWIDTH_HEAD = 26,
    parameter integer ADR_WIDTH = 14
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire TRGG_START_CALC,
    input wire RnW,
    input wire [ADR_WIDTH-'d1:0] ADR,
    input wire [BITWIDTH_SYS-'d1:0] DATA_IN,
    output reg [BITWIDTH_SYS-'d1:0] DATA_OUT,
    output wire [BITWIDTH_HEAD-'d1:0] DATA_HEAD,
    output wire DATA_VALID,
    // --- Network (NET_RSTN is low as long as the skeleton is not selected)
    output wire NET_RSTN,
    output wire NET_DO_CALC,
    input wire NET_MOD_RDY,
    input wire [NUM_READ_IN*$clog2(SIZE_INPUT + 'd1)-'d1:0] NET_ADR_IN,
    output wire [NUM_READ_IN*BITWIDTH_IN-'d1:0] NET_DATA_IN,
    input wire [SIZE_OUTPUT*BITWIDTH_OUT-'d1:0] NET_DATA_OUT,
    input wire NET_DATA_VALID
);

    localparam integer IDX_WIDTH = ADR_WIDTH - 'd2;
    localparam [1:0] AREA_REG = 2'd0, AREA_IN = 2'd1, AREA_OUT = 2'd2;
    localparam [IDX_WIDTH-'d1:0] ADR_STATUS = 'd0, ADR_CYCLES_L = 'd1, ADR_CYCLES_H = 'd2,
                                 ADR_SIZE_IN_L = 'd3, ADR_SIZE_IN_H = 'd4,
                                 ADR_SIZE_OUT_L = 'd5, ADR_SIZE_OUT_H = 'd6;
    localparam integer NUM_IN_HEAD = (SIZE_INPUT > 63) ? 63 : SIZE_INPUT;
    localparam integer NUM_OUT_HEAD = (SIZE_OUTPUT > 63) ? 63 : SIZE_OUTPUT;
    localparam integer BITS_ADR_IN = $clog2(SIZE_INPUT + 'd1);
    localparam [IDX_WIDTH-'d1:0] ADR_HASH = 'd7;
    localparam integer NUM_HASH_BYTES = 8;
    // Hash of the files of the network, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] NETWORK_HASH = 64'h0000000000000000;

    // The numbers of values of the header have only 6 bit, the real numbers are in SIZE_IN/SIZE_OUT
    assign DATA_HEAD = {4'd7, NUM_IN_HEAD[5:0], NUM_OUT_HEAD[5:0], BITWIDTH_IN[4:0], BITWIDTH_OUT[4:0]};

    reg [SIZE_OUTPUT*BITWIDTH_OUT-'d1:0] out_buffer = 'd0;
    reg running, done, mod_rdy_q;
    reg [15:0] cycle_cnt, cycles;

    wire select = RSTN && EN;
    wire [1:0] area = ADR[ADR_WIDTH-'d1-:2];
    wire [IDX_WIDTH-'d1:0] idx = ADR[IDX_WIDTH-'d1:0];
    // MOD_RDY of the network can depend on DO_CALC, so the registered value is used (no combinational loop)
    wire start_run = TRGG_START_CALC && mod_rdy_q && !running;

    assign NET_RSTN = select;
    assign NET_DO_CALC = start_run;
    assign DATA_VALID = done && !running;

    // --- Input memory: registered write, one copy of the distributed RAM for each read port
    reg wr_en_q;
    reg [BITS_ADR_IN-'d1:0] wr_adr_q;
    reg [BITWIDTH_IN-'d1:0] wr_data_q;
    wire wr_in = select && !RnW && (area == AREA_IN) && (idx < SIZE_INPUT);
    always@(posedge CLK_SYS) begin
        wr_en_q <= wr_in;
        wr_adr_q <= SIZE_INPUT - 'd1 - idx;
        wr_data_q <= DATA_IN[BITWIDTH_IN-'d1:0];
    end

    genvar gi;
    generate
        for(gi = 'd0; gi < NUM_READ_IN; gi = gi + 'd1) begin : IN_PORT
            (* ram_style = "distributed" *) reg [BITWIDTH_IN-'d1:0] memory [0:(2**BITS_ADR_IN)-'d1];
            integer k;
            initial begin
                for(k = 'd0; k < 2**BITS_ADR_IN; k = k + 'd1) begin
                    memory[k] = 'd0;
                end
            end
            always@(posedge CLK_SYS) begin
                if(wr_en_q) begin
                    memory[wr_adr_q] <= wr_data_q;
                end
            end
            assign NET_DATA_IN[gi*BITWIDTH_IN+:BITWIDTH_IN] = memory[NET_ADR_IN[gi*BITS_ADR_IN+:BITS_ADR_IN]];
        end
    endgenerate

    // --- Control lines
    always@(posedge CLK_SYS) begin
        mod_rdy_q <= NET_MOD_RDY && select;
        if(!select) begin
            running <= 1'd0;
            done <= 1'd0;
            cycle_cnt <= 'd0;
            cycles <= 'd0;
        end else begin
            if(start_run) begin
                running <= 1'd1;
                done <= 1'd0;
                cycle_cnt <= 'd1;
            end else if(running) begin
                cycle_cnt <= cycle_cnt + 'd1;
                if(NET_DATA_VALID) begin
                    running <= 1'd0;
                    done <= 1'd1;
                    cycles <= cycle_cnt;
                    out_buffer <= NET_DATA_OUT;
                end
            end
        end
    end

    // --- Read data (value of the address which is applied, the middleware handles the timing)
    wire signed [BITWIDTH_OUT-'d1:0] out_value = (idx < SIZE_OUTPUT) ?
        out_buffer[(SIZE_OUTPUT-'d1-idx)*BITWIDTH_OUT+:BITWIDTH_OUT] : 'd0;
    always@(*) begin
        DATA_OUT = 'd0;
        case(area)
            AREA_OUT:       DATA_OUT = out_value;
            AREA_REG: begin
                case(idx)
                    ADR_STATUS:     DATA_OUT = {{(BITWIDTH_SYS-'d3){1'd0}}, NET_MOD_RDY, done, running};
                    ADR_CYCLES_L:   DATA_OUT = cycles[7:0];
                    ADR_CYCLES_H:   DATA_OUT = cycles[15:8];
                    ADR_SIZE_IN_L:  DATA_OUT = SIZE_INPUT[7:0];
                    ADR_SIZE_IN_H:  DATA_OUT = SIZE_INPUT[15:8];
                    ADR_SIZE_OUT_L: DATA_OUT = SIZE_OUTPUT[7:0];
                    ADR_SIZE_OUT_H: DATA_OUT = SIZE_OUTPUT[15:8];
                    default: begin
                        if(idx >= ADR_HASH && idx < ADR_HASH + NUM_HASH_BYTES) begin
                            DATA_OUT = NETWORK_HASH[(NUM_HASH_BYTES - 'd1 - (idx - ADR_HASH))*8 +: 8];
                        end else begin
                            DATA_OUT = 'd0;
                        end
                    end
                endcase
            end
            default:        DATA_OUT = 'd0;
        endcase
    end
endmodule
