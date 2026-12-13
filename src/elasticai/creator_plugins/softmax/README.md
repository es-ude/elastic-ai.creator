# Verilog Softmax for Deep Neural Networks

`SOFTMAX` computes the softmax over each row of `NUM_INPUTS` values with two precomputed
look-up tables and one multiplier, without a divider. It has the same handshake as `LINEAR_ARRAY` and
`CONV1D`:

| Port         | Direction | Description                                                          |
|--------------|-----------|----------------------------------------------------------------------|
| `CLK_SYS`    | in        | Clock                                                                |
| `RSTN`       | in        | Synchronous reset, active low                                        |
| `EN`         | in        | Enable. Low during a run aborts it                                   |
| `DO_CALC`    | in        | The rising edge starts a run                                         |
| `MOD_RDY`    | out       | High while no run is active                                          |
| `ADR_IN`     | out       | Address of the input value, `$clog2(NUM_ROWS * NUM_INPUTS + 1)` bits  |
| `DATA_IN`    | in        | The input value of `ADR_IN`, combinational read, stable during a run  |
| `ADR_OUT`    | in        | `NUM_RD` addresses of results                                         |
| `DATA_OUT`   | out       | `NUM_RD` results of these addresses (combinational read)              |
| `DATA_VALID` | out       | High when `DATA_OUT` holds the result of the last complete run        |

`DATA_VALID` is low while `EN` is low. After an aborted run it stays low until
the next complete run. Element 0 is placed at the MSB (address `NUM_ROWS * NUM_INPUTS - 1 - i` for
element `i`), rows follow each other as in `torch.flatten`. With `NUM_RD = NUM_ROWS * NUM_INPUTS` and
`ADR_OUT[k] = k` `DATA_OUT` is the vector of all results.

## Computation

For each row with the maximum `m`:

```text
e_i = LUT_EXP[m - x_i]                  (0 beyond the table)
S   = sum(e_i) = 2^p * (1 + f)          (p: position of the leading one of S)
r   = LUT_RECIP[upper RECIP_ADDR bits of f]
y_i = saturate(floor(e_i * r / 2^(SHIFT + p)) + Z_Y)
```

`LUT_RECIP` holds the precomputed reciprocal of the normalized sum `1 + f`, so the division becomes a
look-up, a multiplication and a shift. A run takes `NUM_ROWS * (3 * NUM_INPUTS + 6)` cycles (the exponential and the output path are pipelined). The module
stores no copy of the inputs; it reads each value three times per row through `ADR_IN` / `DATA_IN`.

| Parameter      | Description                                                  |
|----------------|--------------------------------------------------------------|
| `BITWIDTH_IN`  | Bitwidth of the inputs                                       |
| `BITWIDTH_OUT` | Bitwidth of the outputs                                      |
| `NUM_INPUTS`   | Number of values in one row (the softmax dimension)          |
| `NUM_ROWS`     | Number of rows in one run                                    |
| `BITS_EXP`     | Bitwidth of the entries in `LUT_EXP` (unsigned)              |
| `BITS_RECIP`   | Bitwidth of the entries in `LUT_RECIP` (unsigned)            |
| `RECIP_ADDR`   | Address bits of `LUT_RECIP`, which has `2^RECIP_ADDR` entries |
| `SHIFT`        | Right shift of `e_i * r` in addition to `p`                  |
| `Z_Y`          | Offset added to the result, e.g. the output zero point       |
| `LUT_EXP`      | Table of the exponential function, one entry per distance    |
| `LUT_RECIP`    | Table of the reciprocal of `1 + f`                           |

The generator takes the tables as lists of integers, sets `NUM_LUT` and checks all values. `LUT_EXP`
has at most `2^BITWIDTH_IN` entries and `LUT_EXP[0]` has to be larger than 0, so the sum is never 0.
`recip_table(recip_addr, scale)` in `src/softmax.py` computes `LUT_RECIP` as `ceil(scale / (1 + f))`
with `f = idx / 2^RECIP_ADDR`; rounding up keeps the reciprocal of a power of two exact.

## Multiplier

`SOFTMAX` instantiates `MULT_UNSIGNED` with `BITWIDTH = max(BITS_EXP, BITS_RECIP)` from the
`multipliers` plugin. `load_and_plugin` writes it next to the softmax module,
or into `path2shared`:

- `use_lut_mult=False` (default): `mult_dsp_unsigned`, uses the DSP slices.
- `use_lut_mult=True`: `mult_lut_unsigned`, only logic cells, for FPGAs without hardware
  multipliers. Also writes `ADDER_FULL` and `ADDER_HALF` from the `adders`
  plugin.

## Number formats

- **Fixed-point:** `nn.fixed_point.Softmax` uses the same format at input and output with `F =
  frac_bits` fraction bits. `LUT_EXP[u] = round(exp(-u * 2^-F) * 2^exp_frac_bits)`, the table ends
  before the first entry which rounds to 0. `LUT_RECIP = recip_table(recip_addr_bits, 2^(F + 4))`,
  `SHIFT = 4` and `Z_Y = 0`. The result is at most 1 step below and 0.25 steps above the exact softmax.
  The layer's `forward` is bit exact to the hardware, `save_to(..., use_lut_mult=...)` selects the
  multiplier.
- **Integer-only and mixed precision:** the tables, `SHIFT` and `Z_Y`
  take the scale and zero points of the input and output. With different
  bitwidths at input and output, `BITWIDTH_IN` and `BITWIDTH_OUT` differ. There
  is no software layer for these formats yet.
