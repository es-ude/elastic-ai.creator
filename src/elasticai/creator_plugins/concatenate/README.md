# Verilog Concatenation for Deep Neural Networks

This plugin provides a combinatorial module which joins two inputs along the
last dimension (input `A` and `B`, output `Q`, no clock). It is the hardware
counterpart of `elasticai.creator.nn.fixed_point.Concatenate`.

| Module      | Parameters                                                   |
|-------------|--------------------------------------------------------------|
| CONCATENATE | `BITWIDTH`, `NUM_CHANNELS`, `NUM_INPUTS_A`, `NUM_INPUTS_B`   |

All parameters have to be given when a module is generated with this plugin.
The values are packed into one bus, with value 0 at the MSBs, as in the other
modules. `A = [NUM_CHANNELS][NUM_INPUTS_A]`, `B = [NUM_CHANNELS][NUM_INPUTS_B]`
and `Q = [NUM_CHANNELS][NUM_INPUTS_A + NUM_INPUTS_B]`: in each channel the
values of `A` are followed by the values of `B`. A vector of the shape
`(batch, in_features)` is a single channel (`NUM_CHANNELS = 1`). Both inputs
and the output have the same bit width and format, there is no quantization.

The module only joins the last dimension. The software layer raises a
`NotImplementedError` in `create_design` for another dimension or for inputs
which are not of the shape `(batch, in_features)` or
`(batch, num_channels, in_features)`.

```python
layer = Concatenate(total_bits=8)
layer(inputs1, inputs2)  # one forward pass sets the sizes
layer.create_design("join").save_to(destination, take_vhdl=False)
```

State: the module is not simulated yet.
