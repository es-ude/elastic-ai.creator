# Layers in Verilog

The Verilog layers (plugins `linear`, `conv1d` (also grouped, pointwise and depthwise separable), `softmax`, `act_func` and `pooling`; `CONV1D_*` can pool while it computes, or a serial pooling module follows it) have one of two
interfaces:

* **Sequential** (`LINEAR_*`, `CONV1D_*`, `ARGMAX`, `SOFTMAX`): clocked, a run is started with `DO_CALC` and ends
  with `DATA_VALID`. `LINEAR_*`, `CONV1D_*` and `ARGMAX` read their inputs by address, see
  [Reading by address](#reading-by-address).
* **Combinational** (activation functions, flatten): `A` in, `Q` out, no clock.

The parameters and the arithmetic of each module are described in its file header and in the README
of its plugin.

> The waveforms in this file are **drawn from the RTL source, they are not recorded from a simulation**.
> The cycle counts are the same as the ones the testbenches expect. The figures of the interfaces show the
> `VEC_IN` vector of the earlier version, all layers have the signals of
> [Reading by address](#reading-by-address) instead.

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
| `ADR_IN` | out | `NUM_MULT * $clog2(N_IN + 1)` | One input address for each multiplier lane (`SOFTMAX`: one address) |
| `DATA_IN` | in | `NUM_MULT * BITWIDTH` | The values at the addresses `ADR_IN`, same clock cycle, see [Reading by address](#reading-by-address) |
| `ADR_OUT` | in | `NUM_RD * $clog2(N_OUT + 1)` | Addresses of the results which the next layer reads |
| `MOD_RDY` | out | 1 | The layer can take a new run, and in the BRAM variants new parameters |
| `DATA_VALID` | out | 1 | `DATA_OUT` is the result of the last run |
| `DATA_OUT` | out | `N_OUT * BITWIDTH` (`NUM_RD * BITWIDTH` for `LINEAR_*`, `CONV1D_*`) | All outputs. `LINEAR_*` and `CONV1D_*` provide the words at the addresses `ADR_OUT` instead, see [Reading by address](#reading-by-address) |
| `PARAM_WE` | in | 1 | `LINEAR_BRAM*` only: write enable. Tie to 0 if unused |
| `PARAM_ADR` | in | `$clog2(SIZE_OUTPUT * (SIZE_INPUT + NUM_MULT))` | `LINEAR_BRAM*` only: address |
| `PARAM_DIN` | in | `BITWIDTH` | `LINEAR_BRAM*` only: value to write |

### Data order

The first software (PyTorch) value is in the most significant bits. Multi-dimensional data is ordered as
`torch.flatten`, e.g. channel by channel for `CONV1D` and row by row for `SOFTMAX`:

```
VEC_IN  = { x[0], x[1], ..., x[N_IN-1]  }       x[m] = VEC_IN[(N_IN-1-m) * BITWIDTH +: BITWIDTH]
DATA_OUT = { y[0], y[1], ..., y[N_OUT-1] }       y[k] = DATA_OUT[(N_OUT-1-k) * BITWIDTH +: BITWIDTH]
```

### Reading by address

A layer with the address interface does not get its inputs as one vector. In each cycle of a run it
puts one address for each multiplier lane on `ADR_IN` (lane `l` in `ADR_IN[l * ADR_WIDTH +: ADR_WIDTH]`,
`ADR_WIDTH = $clog2(N_IN + 1)`) and takes the values from `DATA_IN[l * BITWIDTH +: BITWIDTH]`. `DATA_IN`
has to follow `ADR_IN` in the same clock cycle (asynchronous read). The address `a` is the element `a` of
the input in the order of `torch.flatten`.

The layer keeps its results in a register array which it writes in the order of the calculation. `DATA_OUT`
is not a vector of all results but the words which are read with `ADR_OUT`: `NUM_RD` addresses
(`ADR_OUT[k * ADR_WIDTH +: ADR_WIDTH]`, `ADR_WIDTH = $clog2(N_OUT + 1)`) select `NUM_RD` results, the result of
address `k` is in `DATA_OUT[k * BITWIDTH +: BITWIDTH]` (asynchronous read, valid with `DATA_VALID`). With
`NUM_RD = N_OUT` and `ADR_OUT[k] = k` it is the vector of all results (result `a` in bits `[a * BITWIDTH +: BITWIDTH]`).
`Sequential` connects the layers:

* A layer which reads by address is connected directly to the layer before: `NUM_RD` of the producer is
  `NUM_MULT` of the consumer, `ADR_IN` goes to `ADR_OUT` and `DATA_OUT` to `DATA_IN`. No copy of the results
  exists, and the result array is read through `NUM_RD` ports only, so it can be a LUT-RAM.
* Activation functions between two such layers work on the values of one read. Their `NUM_INPUTS` is
  `NUM_MULT` of the next layer, so only `NUM_MULT` activation functions run in parallel.
* An input layer of the network has no producer: `ADR_IN` and `DATA_IN` of the first layer are the
  ports `ADR_IN` and `DATA_IN` of the network (`NUM_READ_IN` = lanes of the layer, it is connected to `NUM_MULT` of the first layer), so there is no multiplexer. The
  memory with the input values is outside, e.g. a distributed RAM in the skeleton of the test environment.
  Only if the first layer has no read port (a combinational layer at the start), the network has the vector `VEC_IN`.
* The number of multipliers of each clocked layer is a `localparam` of the top module (`NUM_MULT_<INSTANCE>`, e.g.
  `NUM_MULT_I_LINEAR_1`) and the instance uses it. `NUM_RD` of the layer before and `NUM_INPUTS` of the activation
  functions in between follow the same localparam, so the three change together. The first layer has no localparam,
  its `NUM_MULT` is `NUM_READ_IN`. The weights are packed for the `NUM_MULT` the layer was exported with (the words of
  the ROM or the BRAM file have `NUM_MULT` values), so a changed value needs weights exported for it.
* The output of the network is read like the input of a layer: the top module has `ADR_OUT` and `DATA_OUT`
  with `NUM_READ_OUT` words (default 1, the argument `num_read` of `save_to`). `ADR_OUT` goes directly to the last
  layer with a read port (`NUM_RD = NUM_READ_OUT`), activation functions behind it work on `NUM_READ_OUT` values. So
  the last layer of a network is read word by word, `NUM_READ_OUT = N` and the addresses `0 ... N-1` give all values
  at once.
* `ARGMAX` is serial: it reads one value per clock cycle (`SIZE_INPUT` cycles, one comparator) and has a read
  port with one result, the index.
* `MAXPOOLING1D` and `AVGPOOLING1D` are serial as well: they read each window completely (`KERNEL_SIZE` values, one per
  clock cycle, one comparator or adder) and keep the results in registers with a read port. `KERNEL_SIZE` and
  `STRIDE` are free (the average needs a window of a power of two). The same pooling is also part of `CONV1D_*`
  (`POOL_MODE`, `POOL_SIZE`, `POOL_STEP`), which pools while it computes, see the README of the pooling plugin.
* `SOFTMAX` reads one value per clock cycle through `ADR_IN`/`DATA_IN` (three times per row) and has a read port for its
  results like the other layers.
* Layers which do not fit (e.g. different bit widths) get
  the vector: `NUM_RD` of the producer is the number of its results and the top module sets `ADR_OUT` to the
  fixed addresses `0 ... N-1`. A layer which reads by address then reads this vector with a multiplexer in the
  top module, and `DATA_OUT` of the network reads the vector of the last layer with a multiplexer.

The read multiplexer replaces the fan-out of a wide input vector: for `NUM_MULT` lanes only
`NUM_MULT * BITWIDTH` bits are selected in each cycle. A module which is tested alone can use
`elasticai.creator.testing.vector_wrapper.add_vector_input_wrapper`: the wrapper has the vector `VEC_IN`
instead of `ADR_IN`/`DATA_IN` and fixed addresses at `ADR_OUT`, so its `DATA_OUT` is the vector of all results.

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
| `LINEAR_BRAM` | `SIZE_INPUT * SIZE_OUTPUT / NUM_MULT + 2` | changes |
| `LINEAR_BRAM_PIPELINED` | `SIZE_INPUT * SIZE_OUTPUT / NUM_MULT + 3` | holds the last result |
| `CONV1D` | `CH_OUT * L_OUT * CH_IN * KERNEL_SIZE / NUM_MULT + 2` | changes |
| `GROUPED_CONV1D` | `CH_OUT * L_OUT * (CH_IN / GROUPS) * KERNEL_SIZE / NUM_MULT + 2` | changes |
| `POINTWISE_CONV1D` | `CH_OUT * LENGTH * ceil(CH_IN / NUM_MULT) + 2` | changes |
| `DWSEP_CONV1D` | `L_OUT * (CH_IN * ceil(KERNEL_SIZE / NUM_MULT) + CH_OUT * ceil(CH_IN / NUM_MULT)) + 4` | changes |
| `ARGMAX` | `SIZE_INPUT` | holds the index of the last run |
| `SOFTMAX` | `NUM_ROWS * (3 * NUM_INPUTS + 6)` | changes |

`CONV1D` is `CONV1D_ARRAY` or `CONV1D_BRAM` (one cycle more). `GROUPED_CONV1D_ARRAY` and `GROUPED_CONV1D_BRAM` have
the same interface plus the parameter `GROUPS`: the output channels of a group only read the `CH_IN / GROUPS` input
channels of the same group (as `groups` of `torch.nn.Conv1d`, `GROUPS = CH_IN` is a depthwise convolution), the
weights have the shape `[CH_OUT][CH_IN / GROUPS][KERNEL_SIZE]` and `NUM_MULT` has to divide `CH_IN / GROUPS * KERNEL_SIZE`.
The addresses of a window only get an offset of `CH_IN / GROUPS * LENGTH` per group, so the hardware costs
about the same as a `CONV1D` with `CH_IN / GROUPS` input channels. `Conv1d.create_design(...).save_to` uses them for `groups > 1`.

All `*_ARRAY` convolutions read weights and bias as `LINEAR_ARRAY` does: from two `LUTROM_SINGLE_PORT` modules
(`LUTROM_WEIGHTS` with `NUM_MULT` values per word, `LUTROM_BIAS` with one value per output channel), which the
generator writes as `lutrom_single_port_<id>_weights.v` and `lutrom_single_port_<id>_bias.v` next to the layer and
whose names it sets with `ROM_MODULE_WEIGHTS` and `ROM_MODULE_BIAS`. The ROMs are read combinationally, so the
cycle counts above do not change. The parameters `WEIGHTS` and `BIAS` of `conv1d.utils.load_and_plugin` still
hold the values, they end up in the ROM modules instead of in the layer.

`POINTWISE_CONV1D_ARRAY` and `POINTWISE_CONV1D_BRAM` (one cycle more) are the convolution with `KERNEL_SIZE = 1`:
they mix the channels at each position (`LENGTH` positions, no `STRIDE`), the weights have the shape
`[CH_OUT][CH_IN]`. The address of a multiplier only advances by `NUM_MULT * LENGTH` per step, so there is no
kernel logic. `NUM_MULT` does not have to divide `CH_IN`: the weights of each output channel are padded with zeros
to a multiple of `NUM_MULT`. `PointwiseConv1d` and `BatchNormedPointwiseConv1d` (the normalization is folded into the
weights) use them.

`DWSEP_CONV1D_ARRAY` and `DWSEP_CONV1D_BRAM` (two cycles more, `+6`) are a depthwise convolution (one kernel of
`KERNEL_SIZE` and `STRIDE` for each input channel) followed by a pointwise convolution without an activation
between them. Both are computed one after the other by the same MAC core. The depthwise results (saturated to
`BITWIDTH`, as the output of a layer) are kept in a buffer inside the module and read by the pointwise phase, so
there is no second layer and no second MAC core. The weights are `[CH_IN][KERNEL_SIZE]` followed by `[CH_OUT][CH_IN]`, each
window padded with zeros to a multiple of `NUM_MULT` (`NUM_MULT` can be any value), the bias has `CH_IN + CH_OUT`
entries. The result is the same as the one of `GROUPED_CONV1D` with `GROUPS = CH_IN` followed by `POINTWISE_CONV1D`.
`DepthwiseSeparableConv1d` and `BatchNormedDepthwiseSeparableConv1d` (the normalization is folded into the pointwise
weights) use them. A pooling can be fused in all of these modules.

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
* Between two sequential layers connect `DATA_OUT` to `A` and `Q` to `VEC_IN` (or
  `DATA_IN`) of the next layer. The `DATA_VALID` of the previous layer also holds for `Q`. The combinational
  path adds to the path into the next layer.
* Flatten uses the [data order](#data-order) of the sequential layers.
* Activation functions process each value on its own: value `k` of `A` gives value `k` of `Q`, so the
  order of the bus is kept. Their `NUM_INPUTS` is not set by the export (default 1); the instantiating
  module sets it.
