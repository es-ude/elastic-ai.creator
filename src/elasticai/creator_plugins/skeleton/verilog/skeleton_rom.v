//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     25.12.2026
// Last Change:     28.12.2026
// Copied on: 	    §{date_copy_created}
// Module Name:     Skeleton for reading a ROM
// Target Devices:  FPGA
// Tool Versions:   1v0
// Processing:      Each value of the ROM is read by its address, a start is not needed
// Dependencies:    LUTROM_SINGLE with NUM_PARALLEL = 1 (lutrom_single_port.v)
//
// State: 	        Simulated, not tested on hardware!
// Improvements:    None
//
// Protocol:        Skeleton interface of the test environment of elasticAI.hw_measurements (test_dut.v)
// Address map:     Read address i*WORDS + k:   word k of value i (filled up with zeros), lowest word first
// ID:              SKELETON_ID is the hash of the Verilog files of the ROM, written by write_rom_skeleton()
// Parameters:      BITWIDTH_SYS    --> Bitwidth of the data bus on the device
//                  BITWIDTH_ADR    --> Bitwidth of the address
// Local ones:      Properties of the ROM, set by write_rom_skeleton()
//                  BITWIDTH_OUT    --> Bitwidth of each value
//                  SIZE_OUTPUT     --> Number of values
//////////////////////////////////////////////////////////////////////////////////

module SKELETON_ROM#(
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

    localparam integer BITWIDTH_OUT = 8;
    localparam integer SIZE_OUTPUT = 8;

    localparam integer WORDS = (BITWIDTH_OUT + BITWIDTH_SYS - 1) / BITWIDTH_SYS;
    localparam integer NUM_OUT_HEAD = (SIZE_OUTPUT > 4095) ? 4095 : SIZE_OUTPUT;
    localparam integer BITS_ADR_ROM = (SIZE_OUTPUT > 1) ? $clog2(SIZE_OUTPUT) : 1;
    // Hash of the files of the ROM, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] SKELETON_ID = 64'h0000000000000000;

    assign DATA_ID = SKELETON_ID;
    assign DATA_HEAD = {4'd2, 12'd0, NUM_OUT_HEAD[11:0], 5'd0, BITWIDTH_OUT[4:0]};

    // Each value can be read directly
    assign BUSY = 1'd0;
    assign MOD_RDY = 1'd1;
    assign DOWNSTREAM_READY = 1'd1;

    wire [BITWIDTH_ADR-1:0] index = ADR / WORDS;
    wire [BITWIDTH_ADR-1:0] word = ADR % WORDS;
    wire [BITS_ADR_ROM-1:0] rom_adr = index;
    wire [BITWIDTH_OUT-1:0] rom_data;
    wire [WORDS*BITWIDTH_SYS-1:0] rom_words = rom_data;
    assign DATA_OUT = (index < SIZE_OUTPUT) ? rom_words[word*BITWIDTH_SYS+:BITWIDTH_SYS] : 'd0;

    ROM_TOP ROM (
        .CLK_RAM(CLK_SYS),
        .EN(RSTN && EN),
        .ADR(rom_adr),
        .DOUT(rom_data)
    );
endmodule
