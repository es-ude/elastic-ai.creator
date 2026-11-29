//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     17.02.2023 23:08:27
// Last Change:     29.11.2026, 15:33:07
// Copied on: 	    §{date_copy_created}
// Module Name:     Template for building a single-port BlockRAM on device
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v0
// Processing:      Data applied on posedge CLK_RAM
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH    --> Bitwidth of input data
//                  RAMWIDTH    --> Number of cells to store data
//                  DATAFILE    --> Absolute path to file with initial values (if "" zero)
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module BRAM_SINGLE#(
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

    (* ram_style = "block" *)
    reg [BITWIDTH-1:'d0] bram_block ['d0:RAMWIDTH-'d1];

    initial begin
        if(DATAFILE != "") begin
            $readmemh(DATAFILE, bram_block, 'd0, RAMWIDTH-1);
        end
    end
           
    integer i0; 
    always @(posedge CLK_RAM) begin
        if (EN) begin
            if (WE) begin
                bram_block[ADR] <= DIN;
            end else begin
                DOUT <= bram_block[ADR];
            end
        end
    end
endmodule
