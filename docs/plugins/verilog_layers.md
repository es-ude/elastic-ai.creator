# Layers in Verilog

The Verilog layers (plugins `linear`, `conv1d`, `softmax`, `act_func` and `pooling`) have one of two
interfaces:

* **Sequential** (`LINEAR_*`, `CONV1D`, `SOFTMAX`): clocked, a run is started with `DO_CALC` and ends
  with `DATA_VALID`.
* **Combinational** (activation functions, pooling, flatten, ArgMax): `A` in, `Q` out, no clock.

The parameters and the arithmetic of each module are described in its file header and in the README
of its plugin.

> The waveforms in this file are **drawn from the RTL source, they are not recorded from a simulation**.
> The cycle counts are the same as the ones the testbenches expect.

## Sequential interface

![Interface of LINEAR_ARRAY and LINEAR_ARRAY_PIPELINED](verilog_img/if_linear_array.svg)

![Interface of LINEAR_BRAM and LINEAR_BRAM_PIPELINED](verilog_img/if_linear_bram.svg)

### Signals

All inputs are sampled at the rising edge of `CLK_SYS`. `N_IN` and `N_OUT` are the numbers of input and
output values of the module.

| Signal | Direction | Width | Description |
| --- | --- | --- | --- |
| `CLK_SYS` | in | 1 | Clock |
| `RSTN` | in | 1 | Synchronous reset, active low. Clears `DATA_OUT`, not a BRAM |
| `EN` | in | 1 | Enable, see [EN](#en) |
| `DO_CALC` | in | 1 | A rising edge starts one run. The length of the pulse does not matter |
| `DATA_IN` | in | `N_IN * BITWIDTH` | All inputs. Keep them stable from `DO_CALC` until `DATA_VALID` is high again |
| `MOD_RDY` | out | 1 | The layer can take a new run, and in the BRAM variants new parameters |
| `DATA_VALID` | out | 1 | `DATA_OUT` is the result of the last run |
| `DATA_OUT` | out | `N_OUT * BITWIDTH` | All outputs |
| `PARAM_WE` | in | 1 | `LINEAR_BRAM*` only: write enable. Tie to 0 if unused |
| `PARAM_ADR` | in | `$clog2(SIZE_OUTPUT * (SIZE_INPUT + NUM_MULT))` | `LINEAR_BRAM*` only: address |
| `PARAM_DIN` | in | `BITWIDTH` | `LINEAR_BRAM*` only: value to write |

### Data order

The first software (PyTorch) value is in the most significant bits. Multi-dimensional data is ordered as
`torch.flatten`, e.g. channel by channel for `CONV1D` and row by row for `SOFTMAX`:

```
DATA_IN  = { x[0], x[1], ..., x[N_IN-1]  }       x[m] = DATA_IN[(N_IN-1-m) * BITWIDTH +: BITWIDTH]
DATA_OUT = { y[0], y[1], ..., y[N_OUT-1] }       y[k] = DATA_OUT[(N_OUT-1-k) * BITWIDTH +: BITWIDTH]
```

### Handshake

* Raise `DO_CALC` only while `MOD_RDY` is high. Edges while `MOD_RDY` is low are ignored.
* `DO_CALC` has to be low at one rising clock edge with `EN` high before the next rising edge of
  `DO_CALC` can be detected. This also holds after the reset.
* After the reset `DATA_VALID` is high while `EN` is high, although nothing was calculated yet
  (`DATA_OUT` is zero). To get a result, start a run and wait until `DATA_VALID` was low and is high again.
* In the pipelined variants `MOD_RDY` is high one cycle before `DATA_VALID`.
* In the cycle after the edge of `DO_CALC`, `MOD_RDY` and `DATA_VALID` are still high. The BRAM variants
  ignore parameter writes in this cycle.

| Module | `DATA_VALID` low for (clock cycles) | `DATA_OUT` during a run |
| --- | --- | --- |
| `LINEAR_ARRAY` | `SIZE_INPUT * SIZE_OUTPUT / NUM_MULT + 2` | changes |
| `LINEAR_ARRAY_PIPELINED` | `SIZE_INPUT * SIZE_OUTPUT / NUM_MULT + 3` | holds the last result |
| `LINEAR_BRAM` | `SIZE_OUTPUT * (SIZE_INPUT / NUM_MULT + 1) + 2` | changes |
| `LINEAR_BRAM_PIPELINED` | `SIZE_OUTPUT * (SIZE_INPUT / NUM_MULT + 1) + 3` | holds the last result |
| `CONV1D` | `CH_OUT * L_OUT * CH_IN * KERNEL_SIZE / NUM_MULT + 2` | changes |
| `SOFTMAX` | `NUM_ROWS * (3 * NUM_INPUTS + 1)` | changes |

### Waveforms

All examples use `SIZE_INPUT=4`, `SIZE_OUTPUT=2` and `NUM_MULT=2`. Cycle 0 is the first cycle in which
`DO_CALC` is high. `CONV1D` and `SOFTMAX` behave like `LINEAR_ARRAY`, only the number of cycles differs.

#### LINEAR_ARRAY

![Waveform of LINEAR_ARRAY](verilog_img/wave_linear_array.svg)

#### LINEAR_ARRAY_PIPELINED

![Waveform of LINEAR_ARRAY_PIPELINED](verilog_img/wave_linear_array_pipelined.svg)

#### LINEAR_BRAM

![Waveform of LINEAR_BRAM](verilog_img/wave_linear_bram.svg)

#### LINEAR_BRAM_PIPELINED

![Waveform of LINEAR_BRAM_PIPELINED](verilog_img/wave_linear_bram_pipelined.svg)

### EN

![Waveform of a run which is aborted with EN](verilog_img/wave_enable_abort.svg)

* `DATA_VALID` is low while `EN` is low.
* `EN` low during a run aborts it. `DATA_VALID` stays low until the next complete run, and `DATA_OUT`
  must not be used (the pipelined variants keep the last complete result). This also holds if `EN`
  is low in the cycle after the edge of `DO_CALC`: the run does not start, also not later.
* `MOD_RDY` does not depend on `EN`.
* The edge detection of `DO_CALC` is frozen while `EN` is low. A `DO_CALC` which rises while `EN` is low
  and stays high starts the run when `EN` is high again.
* `EN` low while idle does not lose the last result: `DATA_VALID` returns with `EN`.

### Writing parameters (BRAM variants)

![Waveform of writing parameters](verilog_img/wave_param_write.svg)

A word is written at each rising edge with `PARAM_WE` and `MOD_RDY` high, except in the cycle which starts
the MAC. Writing does not need `EN`. A word which is written in the cycle where `DO_CALC` rises is already
used by this run. `build_parameter_memory` in `elasticai.creator_plugins.linear.utils` returns all words
in address order.

## Combinational interface

| Signal | Direction | Width | Description |
| --- | --- | --- | --- |
| `A` | in | `N_IN * BITWIDTH_IN` | Signed input values |
| `Q` | out | `N_OUT * BITWIDTH_OUT` | Signed output values, valid after the propagation delay |

* There is no clock, no reset and no handshake.
* Between two sequential layers connect `DATA_OUT` to `A` and `Q` to `DATA_IN` of the next layer. The
  `DATA_VALID` of the previous layer also holds for `Q`. The combinational path adds to the path into the
  next layer.
* Pooling, flatten and ArgMax use the [data order](#data-order) of the sequential layers.
* Activation functions process each value on its own: value `k` of `A` gives value `k` of `Q`, so the
  order of the bus is kept. Their `NUM_INPUTS` is not set by the export (default 1); the instantiating
  module sets it.
