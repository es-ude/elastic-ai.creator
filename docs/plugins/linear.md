# Linear layers in Verilog

Fully connected layers for inference with fixed-point (FxP) numbers. The Verilog code is part of the
plugin `src/elasticai/creator_plugins/linear`.

| Module | Weights and bias | `DATA_VALID` low for (clock cycles) | `DATA_OUT` during a run |
| --- | --- | --- | --- |
| `LINEAR_ARRAY` | constants in the module | `SIZE_INPUT * SIZE_OUTPUT / NUM_MULT + 2` | changes while the results are shifted in |
| `LINEAR_ARRAY_PIPELINED` | constants in the module | `SIZE_INPUT * SIZE_OUTPUT / NUM_MULT + 3` | holds the last result |
| `LINEAR_BRAM` | one dual-port BRAM, writable | `SIZE_OUTPUT * (SIZE_INPUT / NUM_MULT + 1) + 2` | changes while the results are shifted in |
| `LINEAR_BRAM_PIPELINED` | one dual-port BRAM, writable | `SIZE_OUTPUT * (SIZE_INPUT / NUM_MULT + 1) + 3` | holds the last result |

`LINEAR_BRAM` needs one cycle per neuron more than `LINEAR_ARRAY`, because the bias is read from the BRAM too.

> The waveforms in this file are **drawn from the RTL source, they are not recorded from a simulation**.
> The cycle counts are the same as the ones the testbenches expect.

## Interfaces

![Interface of LINEAR_ARRAY and LINEAR_ARRAY_PIPELINED](linear_img/if_linear_array.svg)

![Interface of LINEAR_BRAM and LINEAR_BRAM_PIPELINED](linear_img/if_linear_bram.svg)

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `BITWIDTH` | 8 | Width of inputs, outputs, weights and bias |
| `SIZE_INPUT` | 4 | Number of inputs, has to be divisible by `NUM_MULT` |
| `SIZE_OUTPUT` | 3 | Number of outputs (neurons) |
| `NUM_MULT` | 1 | Number of multipliers. The BRAM variants support 1 and 2 |
| `BITS_SCALE_BIAS` | 0 | Left shift of the bias before it is added to the accumulator |
| `BITS_SCALE_DOUT` | 0 | Right shift of the accumulator to get the output |
| `BRAM_PATH` | `""` | `LINEAR_BRAM` only: file with the initial BRAM content, `""` for none |

`LINEAR_ARRAY` keeps weights and bias in the local parameters `WEIGHTS` and `BIAS`, and the accumulator
oversizing in `BITS_OVERSIZE`. The code generator sets them. In the BRAM variants `BITS_OVERSIZE` is
`$clog2(SIZE_INPUT + 1)`. `LINEAR_BRAM_PIPELINED` has no parameter `BRAM_PATH`.

## Signals

All inputs are sampled at the rising edge of `CLK_SYS`.

| Signal | Direction | Width | Description |
| --- | --- | --- | --- |
| `CLK_SYS` | in | 1 | Clock |
| `RSTN` | in | 1 | Synchronous reset, active low. Clears `DATA_OUT`, not the BRAM |
| `EN` | in | 1 | Enable, see [EN](#en) |
| `DO_CALC` | in | 1 | A rising edge starts one run. The length of the pulse does not matter |
| `DATA_IN` | in | `SIZE_INPUT * BITWIDTH` | All inputs. Keep them stable from `DO_CALC` until `DATA_VALID` is high again |
| `MOD_RDY` | out | 1 | The layer can take a new run, and in the BRAM variants new parameters |
| `DATA_VALID` | out | 1 | `DATA_OUT` is the result of the last run |
| `DATA_OUT` | out | `SIZE_OUTPUT * BITWIDTH` | All outputs |
| `PARAM_WE` | in | 1 | BRAM variants: write enable. Tie to 0 if unused |
| `PARAM_ADR` | in | `$clog2(SIZE_OUTPUT * (SIZE_INPUT + NUM_MULT))` | BRAM variants: address, see [memory](#bram-content) |
| `PARAM_DIN` | in | `BITWIDTH` | BRAM variants: value to write |

## Handshake

* Raise `DO_CALC` only while `MOD_RDY` is high. Edges while `MOD_RDY` is low are ignored.
* `DO_CALC` has to be low at one rising clock edge with `EN` high before the next rising edge of
  `DO_CALC` can be detected. This also holds after the reset.
* After the reset `DATA_VALID` is high while `EN` is high, although nothing was calculated yet
  (`DATA_OUT` is zero). To get a result, start a run and wait until `DATA_VALID` was low and is high again.
* In the pipelined variants `MOD_RDY` is high one cycle before `DATA_VALID`.
* In the cycle after the edge of `DO_CALC`, `MOD_RDY` and `DATA_VALID` are still high. The BRAM variants
  ignore parameter writes in this cycle.

## Waveforms

All examples use `SIZE_INPUT=4`, `SIZE_OUTPUT=2` and `NUM_MULT=2`. Cycle 0 is the first cycle in which
`DO_CALC` is high.

### LINEAR_ARRAY

![Waveform of LINEAR_ARRAY](linear_img/wave_linear_array.svg)

### LINEAR_ARRAY_PIPELINED

![Waveform of LINEAR_ARRAY_PIPELINED](linear_img/wave_linear_array_pipelined.svg)

### LINEAR_BRAM

![Waveform of LINEAR_BRAM](linear_img/wave_linear_bram.svg)

### LINEAR_BRAM_PIPELINED

![Waveform of LINEAR_BRAM_PIPELINED](linear_img/wave_linear_bram_pipelined.svg)

### EN

![Waveform of a run which is aborted with EN](linear_img/wave_enable_abort.svg)

* `DATA_VALID` is low while `EN` is low.
* `EN` low during a run aborts it. `DATA_VALID` stays low until the next complete run, and `DATA_OUT`
  must not be used (the pipelined variants keep the last complete result). This also holds if `EN`
  is low in the cycle after the edge of `DO_CALC`: the run does not start, also not later.
* `MOD_RDY` does not depend on `EN`.
* The edge detection of `DO_CALC` is frozen while `EN` is low. A `DO_CALC` which rises while `EN` is low
  and stays high starts the run when `EN` is high again.
* `EN` low while idle does not lose the last result: `DATA_VALID` returns with `EN`.

## Fixed-point format

`DATA_IN`, `DATA_OUT`, weights and bias are signed two's complement numbers with `BITWIDTH` bits. For a
format with `F` fraction bits set `BITS_SCALE_BIAS = F` and `BITS_SCALE_DOUT = F` (the Python export
does this). With the integer values of these numbers each output is

```
y = saturate( ( (bias << F) + sum(w[i] * x[i]) + (1 << (F - 1)) ) >> F )
```

* The products have `2F` fraction bits, therefore the bias is shifted left by `F`.
* The result is rounded half up (ties towards plus infinity): half an output LSB is added before the
  right shift. It is loaded together with the bias, which needs no adder as long as
  `BITS_SCALE_DOUT <= BITS_SCALE_BIAS`. For `F = 0` nothing is added.
* The PyTorch layer `Linear` rounds in the same way, as the fixed-point `quantize` rounds half up.
* Only the output saturates, to `-2^(BITWIDTH-1) ... 2^(BITWIDTH-1) - 1`. The accumulator has
  `2 * BITWIDTH + BITS_OVERSIZE` bits.

## Data order

The hardware order is **reversed** compared to the software (PyTorch) order. The first software value is
in the most significant bits:

```
DATA_IN  = { x[0], x[1], ..., x[SIZE_INPUT-1]  }
DATA_OUT = { y[0], y[1], ..., y[SIZE_OUTPUT-1] }
```

| Software index | Bits |
| --- | --- |
| input `x[m]` | `DATA_IN[(SIZE_INPUT-1-m) * BITWIDTH +: BITWIDTH]` |
| output `y[k]` | `DATA_OUT[(SIZE_OUTPUT-1-k) * BITWIDTH +: BITWIDTH]` |

## BRAM content

Each neuron has a block of `SIZE_INPUT + NUM_MULT` words: first its weights, then its bias, and for
`NUM_MULT = 2` one unused word. The blocks are in hardware order, so the last software neuron comes first.
For the software weight `weight[k][m]` and bias `bias[k]`:

```
block      = (SIZE_OUTPUT - 1 - k) * (SIZE_INPUT + NUM_MULT)
weight adr = block + (SIZE_INPUT - 1 - m)
bias   adr = block + SIZE_INPUT
```

`build_parameter_memory(weights, bias, bitwidth, num_mult)` in `elasticai.creator_plugins.linear.utils`
returns all words in address order.

![Waveform of writing parameters](linear_img/wave_param_write.svg)

A word is written at each rising edge with `PARAM_WE` and `MOD_RDY` high, except in the cycle which starts
the MAC. Writing does not need `EN`. A word which is written in the cycle where `DO_CALC` rises is already
used by this run.

## Export from Python

```python
from pathlib import Path

from elasticai.creator.nn.fixed_point import Linear

layer = Linear(in_features=4, out_features=3, total_bits=8, frac_bits=4)
design = layer.create_design("fc1")
design.save_to(Path("build"), take_vhdl=False, num_mult=2, use_bram=True)
```

`use_bram=False` (default) exports `LINEAR_ARRAY`, `use_bram=True` exports `LINEAR_BRAM`. The pipelined
variants are not part of this export.

| | `LINEAR_ARRAY` | `LINEAR_BRAM` |
| --- | --- | --- |
| Layer | `linear_array_fc1.v` | `linear_bram_fc1.v` |
| MAC | `mac_array.v`, `mac_core.v` | `mac_bram.v`, `mac_core.v` |
| Others | `mult_dsp_signed.v` | `mult_dsp_signed.v`, `bram_dual.v`, `fc1_params.mem` |

The Verilog code refers to the `.mem` file by its name only. It has to be found from the working
directory of the simulation or synthesis tool.
