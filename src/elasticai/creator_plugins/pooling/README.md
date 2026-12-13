# Verilog Pooling and Output Layers for Deep Neural Networks

This plugin provides the modules which are no multiplier layers:

- Flatten1d (combinatorial, input `A`, output `Q`, no clock, as the activation functions)
- MaxPooling1d and AvgPooling1d (serial, clocked, read their inputs by address as `LINEAR_ARRAY`, any `KERNEL_SIZE`
  and `STRIDE`, the average needs a window of a power of two and rounds down)
- ArgMax (serial, clocked, reads its inputs by address as `LINEAR_ARRAY`, signed, lowest index wins on ties)

Max and average pooling exist in two forms:

- **Fused** (default): the pooling is part of the convolution (`CONV1D_ARRAY`, `CONV1D_BRAM`, parameters
  `POOL_MODE`, `POOL_SIZE` and `POOL_STEP`). It pools while it computes, so the output register is smaller by the
  factor of the windows and there is no extra pass over the data. `Sequential` fuses a `MaxPooling1d` or
  `AvgPooling1d` which directly follows a `Conv1d` (same bit width and number of channels, any `stride`, for the
  average a window of a power of two). If the windows overlap, several windows are open at the same time, each with
  an accumulator.
- **Own module** (`MAXPOOLING1D`, `AVGPOOLING1D`): a serial layer behind any layer which has a read port. It reads
  each window completely (`NUM_CHANNELS * windows * KERNEL_SIZE` clock cycles, one comparator or adder) and keeps the
  results in registers, which are read with `ADR_OUT` and `DATA_OUT`. `Sequential.save_to(..., fuse_pooling=False)`
  uses this form also behind a convolution, which allows to compare both. A pooling which does not directly follow
  a convolution (e.g. behind an activation function) is always an own module.

For a monotonic activation function such as the ReLU, max pooling and activation commute, so the pooling can be put
directly behind the convolution.

The data of Flatten1d is packed into one bus, with value 0 at the MSBs, as in
`LINEAR_ARRAY` and `CONV1D_ARRAY`. For data of shape `(channels, seq_len)`, sample `t`
of channel `c` has the index `c * seq_len + t`, which is the order of
`torch.flatten`. The module can therefore be connected directly to the linear
and convolution modules.

| Module       | Parameters                                                                |
|--------------|---------------------------------------------------------------------------|
| FLATTEN1D    | `BITWIDTH_IN`, `BITWIDTH_OUT`, `NUM_INPUTS`, `NUM_CHANNELS`               |
| MAXPOOLING1D | `BITWIDTH`, `NUM_INPUTS`, `NUM_CHANNELS`, `KERNEL_SIZE`, `STRIDE`, `NUM_RD` |
| AVGPOOLING1D | `BITWIDTH`, `NUM_INPUTS`, `NUM_CHANNELS`, `KERNEL_SIZE`, `STRIDE`, `NUM_RD` |
| ARGMAX       | `BITWIDTH`, `BITWIDTH_OUT`, `SIZE_INPUT`, `NUM_RD`                        |

All parameters (except `NUM_RD`, which the top module of `Sequential` sets) have to be given when a module is
generated with this plugin. If `BITWIDTH_OUT < BITWIDTH_IN`, Flatten1d outputs the upper bits, as the ReLU does. A
larger `BITWIDTH_OUT` is not supported. For ArgMax, `BITWIDTH_OUT` is the width of the index and has to be at least
`max(1, ceil(log2(SIZE_INPUT)))`.

## ArgMax

`ARGMAX` has the sequential interface of the layers (`CLK_SYS`, `RSTN`, `EN`, `DO_CALC`, `MOD_RDY`, `NEXT_RDY`,
`DATA_VALID`, see [Layers in Verilog](../../../../docs/plugins/verilog_layers.md)) and reads its inputs by address
(`ADR_IN`, `DATA_IN`): one value per clock cycle, so a run takes `SIZE_INPUT` cycles and needs one comparator
independent of `SIZE_INPUT`. The index of the largest value is the result, which is read with `ADR_OUT` and
`DATA_OUT` like the results of the other layers (there is only the result 0, `NUM_RD` words of `DATA_OUT` all give
the index). The address `a` of the input is the element `SIZE_INPUT - 1 - a` of the software layer, the index is the
one of the software layer. `ARGMAX` has no `NUM_CHANNELS`: it takes one vector of `SIZE_INPUT` values and returns one
index, not one per channel, so it is only meant after a `Linear`, not for the output of a `Conv1d`. `Sequential`
does not check this.

## Software layers (fixed-point)

`elasticai.creator.nn.fixed_point` provides one layer for each module. Their
`forward` is bit exact to the hardware.

| Layer          | Arguments                                                    | Input shape                          | Output shape                 |
|----------------|--------------------------------------------------------------|--------------------------------------|------------------------------|
| `MaxPooling1d` | `total_bits`, `kernel_size`, `stride=None`, `padding=0`, `dilation=1`, `ceil_mode=False` | `(batch, num_channels, in_features)` | `(batch, num_channels, out)` |
| `AvgPooling1d` | `total_bits`, `frac_bits`, `kernel_size=None`, `stride=None` | `(batch, num_channels, in_features)` | `(batch, num_channels, out)` |
| `Flatten1d`    | `total_bits`                                                 | `(batch, num_channels, in_features)` | `(batch, num_channels * in_features)` |
| `ArgMax`       | `total_bits`                                                 | `(..., in_features)`                 | `(...)` (index)              |

`out` is `(in_features + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1`
for `MaxPooling1d` (the hardware needs no padding, no dilation and no `ceil_mode`) and
`(in_features - kernel_size) // stride + 1` for `AvgPooling1d`. For `AvgPooling1d` the default `kernel_size=None`
is the whole sequence, so `out` is 1. `ArgMax` is not differentiable and is
only meant for inference.

```python
model = Sequential(Conv1d(...), AvgPooling1d(total_bits=8, frac_bits=4, kernel_size=2), Flatten1d(total_bits=8))
model(torch.zeros(1, 3, 12))
model.create_design("net").save_to(destination, take_vhdl=False)
```

The sequence length and the number of channels are not arguments, the layer
takes them from the inputs of its last forward pass. `create_design` therefore
needs one forward pass before (for a `Sequential` one pass of the whole model).
`create_design(...).save_to` of a `MaxPooling1d` or `AvgPooling1d` writes the serial module `MAXPOOLING1D` or
`AVGPOOLING1D`. Inside a `Sequential` the pooling after a convolution is fused into it, unless `fuse_pooling=False`.

These designs only exist in Verilog, so `take_vhdl=False` is required and the
destination has to be a `pathlib.Path`. The layers can be used in
`elasticai.creator.nn.Sequential`, for example with `ArgMax` after the last
`Linear`. In its Verilog top-level `BITWIDTH_OUT` is then the width of the index,
while `BITWIDTH_IN` is the width of the inputs.

## Tests

Each module has one test of the template with its default parameters
(`test_template`), one test of a generated module with other parameters
(`test_build`) and two tests which compare the generated module with the software
layer (`test_codesign`). The pooling modules and `ARGMAX` are tested through `elasticai.creator.testing.vector_wrapper`, which replaces
`ADR_IN` and `DATA_IN` by the vector `VEC_IN`. The tests of the generators and of the rejected window
sizes of `AvgPooling1d` need no simulator. They are in `tests/unit_tests` and
`tests/system_tests` in the folder `creator_plugins/pooling`. The fused pooling is tested with the convolution
(`conv1d_test.py`, `fuse_pooling_test.py`).
