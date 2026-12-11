# Verilog Identity for Deep Neural Networks

This plugin provides the combinatorial module `IDENTITY` (input `A`, output
`Q`, no clock) which passes all values on unchanged. It is the Verilog
counterpart of `elasticai.creator.nn.BufferedIdentity` and
`BufferlessIdentity`.

| Module   | Parameters                |
|----------|---------------------------|
| IDENTITY | `BITWIDTH_IN`, `BITWIDTH_OUT`, `NUM_INPUTS` |

All parameters have to be given when a module is generated with this plugin.
`BufferlessIdentity(total_bits)` and `BufferedIdentity(total_bits)` take the
number of values per sample (`NUM_INPUTS`) from the last forward pass, or from
the optional argument `num_input_features`. `create_design` of the buffered
layer and the Verilog export of both raise a `RuntimeError` if it is unknown.
`BITWIDTH_OUT` has to be equal to `BITWIDTH_IN`. As the Verilog module has no
memory interface, both are plain wiring. Like the activation functions, the
module has the parameters `NUM_INPUTS` and `BITWIDTH_IN`, so `Sequential` sets
`NUM_INPUTS` from the width of the layer before. The VHDL designs (`BufferedIdentity` with `x_address`, `y_address` and
`done`, and `BufferlessIdentity`) use the templates in `vhdl/`.

State: the module is not simulated yet.
