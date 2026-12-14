//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Create Date:     $date_copy_created
// Module Name:     Top module of the network $layer_name, which connects the layers of a Sequential model
// Processing:      The layers are instantiated in the order of the model and connected by handshake and read ports, see README.
// Parameters:      BITWIDTH_IN     --> Bitwidth of each input value
//                  BITWIDTH_OUT    --> Bitwidth of each output value
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values
//                  NUM_READ_IN     --> Only if the first layer reads by address: number of input values which are read per cycle (lanes of the first layer)
//                  NUM_READ_OUT    --> Number of output values which are read per cycle (set by the export, the layers
//                                      behind the last layer with a read port work on this number of lanes)
// Ports:           CLK_SYS         --> System clock, goes to all clocked layers
//                  RSTN            --> Reset (active low), goes to all clocked layers
//                  EN              --> Enable, goes to all clocked layers. DATA_VALID is low while EN is low
//                  DO_CALC         --> Rising edge starts a run, goes to the first clocked layer
//                  MOD_RDY         --> High if the network can start a run, comes from the first clocked layer
//                  NEXT_RDY        --> High if the module behind the network accepts a result
//                  VEC_IN          --> Only if the first layer does not read by address: input values, element 0 at the MSB, valid with DO_CALC
//                  ADR_IN          --> Only if the first layer reads by address: NUM_READ_IN addresses of the input values, each clog2(SIZE_INPUT + 1)
//                                      bits, address a is the value in slice a of the vector (element SIZE_INPUT-1-a), like the input port of a layer
//                  DATA_IN         --> Only if the first layer reads by address: the NUM_READ_IN values of the addresses ADR_IN, combinational read
//                  ADR_OUT         --> NUM_READ_OUT addresses of the output values, each clog2(SIZE_OUTPUT + 1) bits. The
//                                      address a is the value in slice a of the layer before, element SIZE_OUTPUT-1-a of
//                                      the software model, if it has more than one value
//                  DATA_OUT        --> NUM_READ_OUT output values of the addresses, combinational read, valid with DATA_VALID
//                  DATA_VALID      --> High if DATA_OUT is valid
//////////////////////////////////////////////////////////////////////////////////


module $layer_name#(
    parameter integer BITWIDTH_IN = $bitwidth_in,
    parameter integer BITWIDTH_OUT = $bitwidth_out,
    parameter integer SIZE_INPUT = $size_input,
    parameter integer SIZE_OUTPUT = $size_output,
    parameter integer NUM_READ_OUT = $num_read$input_parameter
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    $data_in_port
    input wire [NUM_READ_OUT*$address_bits_out-1:0] ADR_OUT,
    output wire signed [NUM_READ_OUT* BITWIDTH_OUT-1:0] DATA_OUT,
    output wire DATA_VALID
);
    $multiplier_parameters
    $signal_definitions
    $layer_connections

    $layer_instantiations
endmodule
