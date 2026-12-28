//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     17.02.2023 23:08:27
// Last Change:     04.12.2026, 17:36:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Template for building a dual-port B(lock)RAM on device
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Processing:      Data applied on posedge CLK_RAM, handling to BRAM on negedge CLK_RAM.
//                  Each port has its own process, so that Vivado infers a block RAM.
// Dependencies:    DATA_FILE is optional
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  RAMWIDTH --> Number of cells to store data
//                  DATA_FILE --> String with path to file for initial writing (if "" zero)
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module BRAM_DUAL#(
    parameter integer BITWIDTH = 12,
    parameter integer RAMWIDTH = 32,
    parameter DATAFILE = "bram_preload.mem"
)(
    input wire CLK_RAM,
    input wire EN,
    input wire WE_A, WE_B,
    input wire [((RAMWIDTH > 1) ? $clog2(RAMWIDTH) : 1)-1:0] ADR_A, ADR_B,
    input wire [BITWIDTH-1:0] DIN_A, DIN_B,
    output reg [BITWIDTH-1:0] DOUT_A, DOUT_B
);

    (* ram_style = "block" *)
    reg [BITWIDTH-1:0] bram_block [0:RAMWIDTH-1];

    initial begin
        if(DATAFILE != "") begin
            $readmemh(DATAFILE, bram_block, 0, RAMWIDTH-1);
        end
    end
    
    always @(posedge CLK_RAM) begin
        if(EN) begin
            if(WE_A) begin
                bram_block[ADR_A] <= DIN_A;
            end else begin
                DOUT_A <= bram_block[ADR_A];
            end
        end
    end

    always @(posedge CLK_RAM) begin
        if(EN) begin
            if(WE_B) begin
                bram_block[ADR_B] <= DIN_B;
            end else begin
                DOUT_B <= bram_block[ADR_B];
            end
        end
    end
endmodule
