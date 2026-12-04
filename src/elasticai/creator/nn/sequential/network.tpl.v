//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Create Date:     $date_copy_created
// Module Name:     Top module of the network $layer_name, which connects the layers of a Sequential model
// Processing:      The layers are instantiated in the order of the model. DATA_IN goes to the first layer,
//                  the data of each layer goes to the next one and the last layer drives DATA_OUT.
//                  The rising edge of DO_CALC starts a run. The DATA_VALID of each clocked layer is the
//                  DO_CALC of the next clocked layer, so DATA_VALID of the network is high with the result.
//                  The MOD_RDY of each clocked layer is the NEXT_RDY of the clocked layer before it, so
//                  MOD_RDY of the network is only high if all layers are ready. NEXT_RDY of the network
//                  is the NEXT_RDY of the last layer. Layers without clock (activation, pooling, ...)
//                  only pass the data on.
// Parameters:      BITWIDTH_IN     --> Bitwidth of each input value
//                  BITWIDTH_OUT    --> Bitwidth of each output value
//                  SIZE_INPUT      --> Number of input values
//                  SIZE_OUTPUT     --> Number of output values
// Ports:           CLK_SYS         --> System clock, goes to all clocked layers
//                  RSTN            --> Reset (active low), goes to all clocked layers
//                  EN              --> Enable, goes to all clocked layers. DATA_VALID is low while EN is low
//                  DO_CALC         --> Rising edge starts a run, goes to the first clocked layer
//                  MOD_RDY         --> High if the network can start a run, comes from the first clocked layer
//                  NEXT_RDY        --> High if the module behind the network accepts a result
//                  DATA_IN         --> Input values, element 0 at the MSB, valid with DO_CALC
//                  DATA_OUT        --> Output values, element 0 at the MSB, valid with DATA_VALID
//                  DATA_VALID      --> High if DATA_OUT is valid
//////////////////////////////////////////////////////////////////////////////////


module $layer_name#(
    parameter integer BITWIDTH_IN = $bitwidth_in,
    parameter integer BITWIDTH_OUT = $bitwidth_out,
    parameter integer SIZE_INPUT = $size_input,
    parameter integer SIZE_OUTPUT = $size_output
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [SIZE_INPUT* BITWIDTH_IN-1:0] DATA_IN,
    output wire signed [SIZE_OUTPUT* BITWIDTH_OUT-1:0] DATA_OUT,
    output wire DATA_VALID
);
    $signal_definitions
    $layer_connections

    $layer_instantiations
endmodule
