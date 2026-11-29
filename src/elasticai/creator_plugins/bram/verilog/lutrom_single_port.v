//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     17.02.2023, 23:08:27
// Last Change:     29.11.2026, 14:43:26
// Copied on: 	    §{date_copy_created}
// Module Name:     Template for building a single-port BlockRAM on device
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Processing:      Data applied on posedge CLK_RAM
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH    --> Bitwidth of input data
//                  ROMWIDTH    --> Number of cells to store data
//                  DATAFILE    --> Absolute path to file with initial values (if "" zero)
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module LUTROM #(
    parameter integer BITWIDTH = 8,
    parameter integer ROMWIDTH = 8
)(
    input wire CLK_SYS,
    input wire EN,
        input wire [((ROMWIDTH > 1) ? $clog2(ROMWIDTH) : 1)-1:0] ADR,
    output wire [BITWIDTH-1:0] DOUT
);
    localparam [BITWIDTH * ROMWIDTH -1:0] LUTROM_DATA = { 8'd7, 8'd6, 8'd5, 8'd4, 8'd3, 8'd2, 8'd1, 8'd0 };

    assign DOUT = (EN) ? LUTROM_DATA[ADR*BITWIDTH+:BITWIDTH] : 'd0;

endmodule
