# Verilog Pooling and Output Layers for Deep Neural Networks

This plugin provides combinatorial modules with the same interface as the
activation functions (input `A`, output `Q`, no clock):

- AvgPooling1d (average over windows, by default over the whole sequence, no padding, FxP and integer-only)
- MaxPooling1d (signed, any stride, no padding, no dilation)
- Flatten1d
- ArgMax (signed, lowest index wins on ties)

All values are packed into one bus, with value 0 at the MSBs, as in
`LINEAR_ARRAY` and `CONV1D_ARRAY`. For data of shape `(channels, seq_len)`, sample `t`
of channel `c` has the index `c * seq_len + t`, which is the order of
`torch.flatten`. The modules can therefore be connected directly to the linear
and convolution modules. `NUM_INPUTS` is the sequence length per channel (for
ArgMax: the number of values).

| Module       | Parameters                                                                |
|--------------|---------------------------------------------------------------------------|
| AVGPOOLING1D | see below                                                                 |
| MAXPOOLING1D | `BITWIDTH_IN`, `BITWIDTH_OUT`, `NUM_INPUTS`, `NUM_CHANNELS`, `KERNEL_SIZE`, `STRIDE` |
| FLATTEN1D    | `BITWIDTH_IN`, `BITWIDTH_OUT`, `NUM_INPUTS`, `NUM_CHANNELS`               |
| ARGMAX       | `BITWIDTH_IN`, `BITWIDTH_OUT`, `NUM_INPUTS`                               |

All parameters have to be given when a module is generated with this plugin.
If `BITWIDTH_OUT < BITWIDTH_IN`, MaxPooling1d and Flatten1d output the upper
bits, as the ReLU does. A larger `BITWIDTH_OUT` is not supported. For ArgMax,
`BITWIDTH_OUT` is the width of the index and has to be at least
`max(1, ceil(log2(NUM_INPUTS)))`.

The path through the comparators grows linearly with `KERNEL_SIZE`
(MaxPooling1d) and with `NUM_INPUTS` (ArgMax).

## AvgPooling1d

One output per window of `KERNEL_SIZE` values, the windows start `STRIDE` values
apart (default `KERNEL_SIZE`, so they do not overlap). There are
`(NUM_INPUTS - KERNEL_SIZE) // STRIDE + 1` windows per channel and no padding.
The values at the end of the sequence which do not fill a window are ignored.
The data ordering is the one of `MAXPOOLING1D`:
`Q = [NUM_CHANNELS][(NUM_INPUTS - KERNEL_SIZE) / STRIDE + 1]`.

```text
Q = saturate(floor((sum(window) - KERNEL_SIZE * Z_X) * M_Q / 2^M_Q_SHIFT) + Z_Y)
```

Parameters: `BITWIDTH_IN`, `BITWIDTH_OUT`, `NUM_INPUTS`, `NUM_CHANNELS`,
`KERNEL_SIZE` (default `NUM_INPUTS` in the generator, the global average),
`STRIDE` (default `KERNEL_SIZE`), `Z_X`,
`Z_Y`, `M_Q`, `M_Q_SHIFT`. Unlike the other modules, the output is saturated,
so `BITWIDTH_OUT` may be smaller or larger than `BITWIDTH_IN`.

The result is always rounded down (floor), as in the activation functions, so no
rounding adder is needed. `Linear` and `Conv1d` round half up instead.

- **Integer-only:** take `Z_X`, `Z_Y`, `M_Q` and `M_Q_SHIFT` from the layer after
  `precompute()` (`inputs_QParams.zero_point`, `outputs_QParams.zero_point`,
  `scale_factor_m_q`, `scale_factor_m_q_shift`). `int_forward` of the
  integer-only layers rounds to the nearest value instead, so its result can be
  one step above the result of this module.
- **Fixed-point** with the same format at input and output: the design of
  `nn.fixed_point.AvgPooling1d` chooses the parameters, so that the result is
  bit exact for every window size. For `KERNEL_SIZE = 2^k` it uses
  `Z_X = Z_Y = 0`, `M_Q = 1` and `M_Q_SHIFT = k`. For other sizes it uses
  `Z_X = Z_Y = -2^(BITWIDTH_IN - 1)`, which makes all sums non-negative, and a
  rounded up `M_Q / 2^M_Q_SHIFT` for `1 / KERNEL_SIZE` with enough bits. Very
  large bit widths and windows exceed the 31 bits of `M_Q` and are rejected by
  the generator.

The data ordering is `(channels, seq_len)`, as in MaxPooling1d and
`torch.nn.AvgPool1d`. The integer-only `AVGPooling1d` layers expect
`(seq_len, channels)`, so their data has to be reordered.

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

`ArgMax` is only meant as output stage after a `Linear`, not for the output of a
`Conv1d`. `ARGMAX` has no `NUM_CHANNELS`: it takes one vector of `NUM_INPUTS`
values and returns one index, not one per channel. `Sequential` does not check
this.

```python
layer = AvgPooling1d(total_bits=8, frac_bits=4)
layer(torch.zeros(1, 3, 5))
layer.create_design("avg").save_to(destination, take_vhdl=False)
```

The sequence length and the number of channels are not arguments, the layer
takes them from the inputs of its last forward pass. `create_design` therefore
needs one forward pass before (for a `Sequential` one pass of the whole model).

These designs only exist in Verilog, so `take_vhdl=False` is required and the
destination has to be a `pathlib.Path`. The layers can be used in
`elasticai.creator.nn.Sequential`, for example with `ArgMax` after the last
`Linear`. In its Verilog top-level `BITWIDTH_OUT` is then the width of the index,
while `BITWIDTH_IN` is the width of the inputs. Integer-only versions of the
software layers do not exist yet.

## Tests

Each module has one test of the template with its default parameters
(`test_template`), one test of a generated module with other parameters
(`test_build`) and two tests which compare the generated module with the software
layer (`test_codesign`). `AVGPOOLING1D` also has a test of the saturation
(`test_worst_case`). The tests of the generators and of the scaling of
`AvgPooling1d` need no simulator. They are in `tests/unit_tests` and
`tests/system_tests` in the folder `creator_plugins/pooling`.
