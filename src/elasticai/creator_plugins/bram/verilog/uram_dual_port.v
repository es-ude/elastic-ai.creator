//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     05.12.2026, 16:10:00
// Last Change:     05.12.2026, 16:10:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Template for building a dual-port UltraRAM on device
// Target Devices:  FPGA with UltraRAM (UltraScale+, Versal), not the Spartan-7 of the enV5
// Tool Versions:   1v0
// Processing:      Data applied on posedge CLK_RAM, handling to the UltraRAM on negedge CLK_RAM.
//                  Each port has its own process, so that Vivado infers a block RAM.
// Dependencies:    DATA_FILE is optional
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  RAMWIDTH --> Number of cells to store data
//                  DATA_FILE --> String with path to file for initial writing (if "" zero)
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module URAM_DUAL#(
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

    (* ram_style = "ultra" *)
    reg [BITWIDTH-1:0] uram_block [0:RAMWIDTH-1];

    initial begin
        if(DATAFILE != "") begin
            $readmemh(DATAFILE, uram_block, 0, RAMWIDTH-1);
        end
    end
    
    always @(posedge CLK_RAM) begin
        if(EN) begin
            if(WE_A) begin
                uram_block[ADR_A] <= DIN_A;
            end else begin
                DOUT_A <= uram_block[ADR_A];
            end
        end
    end

    always @(posedge CLK_RAM) begin
        if(EN) begin
            if(WE_B) begin
                uram_block[ADR_B] <= DIN_B;
            end else begin
                DOUT_B <= uram_block[ADR_B];
            end
        end
    end
endmodule
