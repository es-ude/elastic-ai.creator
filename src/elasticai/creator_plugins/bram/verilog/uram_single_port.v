//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     05.12.2026, 16:10:00
// Last Change:     05.12.2026, 16:10:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Template for building a single-port UltraRAM on device
// Target Devices:  FPGA with UltraRAM (UltraScale+, Versal), not the Spartan-7 of the enV5
// Tool Versions:   1v0
// Processing:      Data applied on posedge CLK_RAM
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH    --> Bitwidth of input data
//                  RAMWIDTH    --> Number of cells to store data
//                  DATAFILE    --> Absolute path to file with initial values (if "" zero)
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module URAM_SINGLE#(
    parameter integer BITWIDTH = 12,
    parameter integer RAMWIDTH = 32,
    parameter DATAFILE = "bram_preload.mem"
)(
    input wire CLK_RAM,
    input wire EN,
    input wire WE,
    input wire [((RAMWIDTH > 1) ? $clog2(RAMWIDTH) : 1)-1:0] ADR,
    input wire [BITWIDTH-1:0] DIN,
    output reg [BITWIDTH-1:0] DOUT
);

    (* ram_style = "ultra" *)
    reg [BITWIDTH-1:'d0] uram_block ['d0:RAMWIDTH-'d1];

    initial begin
        if(DATAFILE != "") begin
            $readmemh(DATAFILE, uram_block, 'd0, RAMWIDTH-1);
        end
    end
           
    always @(posedge CLK_RAM) begin
        if (EN) begin
            if (WE) begin
                uram_block[ADR] <= DIN;
            end else begin
                DOUT <= uram_block[ADR];
            end
        end
    end
endmodule
