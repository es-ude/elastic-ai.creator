# Number formats and layers

This page gives an overview of the number formats and layers of
`elasticai.creator`. For installation and a first example see the
[main README](../../../README.md).

## Number formats

| Number format                       | Package          | Quantization                                                                                                                                                                                                                                            | Layers               | Hardware export      |
|-------------------------------------|------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------|----------------------|
| Fixed-point (FxP)                   | `nn.fixed_point` | One signed format, given by `total_bits` and `frac_bits`. Values are clamped and rounded half up. `HardSigmoid`, `LeakyReLU`, `LeakyReLU2`, `PReLU` and `PReLU2` round down, as their hardware does. The gradient passes straight through the rounding. | yes                  | VHDL, partly Verilog |
| Integer-only                        | `nn.integer`     | Scale and zero point per quantized tensor, with `quant_bits` bits. Symmetric or asymmetric, signed or unsigned (`QParams`). After `precompute()`, `int_forward` computes with integers.                                                                 | yes                  | VHDL                 |
| Integer-only, mixed precision (MPQ) | `nn.integer.MPQ` | Like integer-only. A layer either takes over the input parameters of the previous layer (`inheritance`) or requantizes to its own (`requantizer`).                                                                                                      | yes (subset)         | VHDL                 |
| Binary                              | `nn.binary`      | Values are -1 or +1 (sign, 0 gives +1). The gradient passes for inputs in [-1, 1].                                                                                                                                                                      | math operations only | none                 |

`nn.binary` has no layers of its own. Its `MathOperations` can be passed to the
layers in [`base_modules`](base_modules) which accept a `mathops`
argument. The package is a deprecated candidate (removal up to
discussion), as is `nn.fixed_point.mac`.

## Layers

How to read the tables:

- Each row uses one common layer name. The cell shows the class which
  implements it for the number format, and the available hardware export.
- **VHDL**, **Verilog**: the layer can create a design for this language. This
  does not state that the generated hardware has been verified for every
  configuration, see [known limitations](#known-limitations).
- **software only**: the layer exists, but a working hardware export does not.
- **–**: not available.
- FxP classes are imported from `elasticai.creator.nn.fixed_point`, if not
  stated otherwise. For the integer formats the folder is given: the class is
  in a module inside `nn/integer/<folder>/` or `nn/integer/MPQ/<folder>/`, e.g.
  `from elasticai.creator.nn.integer.linear.linear import Linear`.
- The VHDL export of the FxP layers is deprecated and will be replaced by the
  Verilog export in the future, which is still experimental. Building VHDL for
  an FxP layer emits a `FutureWarning`.

### Dense and convolution layers

| Layer                                    | FxP                                                                                                 | Integer-only                                     | Integer-only MPQ          |
|------------------------------------------|-----------------------------------------------------------------------------------------------------|--------------------------------------------------|---------------------------|
| Linear                                   | `Linear`: VHDL, Verilog                                                                             | `Linear` (`linear`): VHDL                        | `Linear` (`linear`): VHDL |
| Linear + BatchNorm1d                     | `BatchNormedLinear`: VHDL, Verilog                                                                  | –                                                | –                         |
| Conv1d                                   | `Conv1d`: VHDL, Verilog                                                                             | `Conv1d` (`conv1d`): VHDL                        | –                         |
| Conv1d + BatchNorm1d                     | `BatchNormedConv1d`: VHDL, Verilog                                                                  | `Conv1dBN` (`conv1dbn`): VHDL                    | –                         |
| Conv1d with groups                       | `Conv1d(groups=...)`: Verilog (`GROUPED_CONV1D_ARRAY`, `GROUPED_CONV1D_BRAM`)                       | –                                                | –                         |
| Conv1d with groups + BatchNorm1d         | `BatchNormedConv1d(groups=...)`: Verilog                                                            | –                                                | –                         |
| DepthwiseConv1d                          | `Conv1d(groups=in_channels)`: Verilog                                                               | `DepthConv1d` (`depthconv1d`): VHDL              | –                         |
| PointwiseConv1d                          | `PointwiseConv1d`: Verilog (`POINTWISE_CONV1D_ARRAY`, `POINTWISE_CONV1D_BRAM`)                      | –                                                | –                         |
| PointwiseConv1d + BatchNorm1d            | `BatchNormedPointwiseConv1d`: Verilog                                                               | `PointConv1dBN` (`pointconv1dbn`): VHDL          | –                         |
| SeparableConv1d (depthwise + pointwise)  | `DepthwiseSeparableConv1d`: Verilog (`DWSEP_CONV1D_ARRAY`, `DWSEP_CONV1D_BRAM`, one MAC core)       | –                                                | –                         |
| SeparableConv1d + BatchNorm1d            | `BatchNormedDepthwiseSeparableConv1d`: Verilog (BatchNorm folded into the pointwise convolution)    | `SepConv1dBN` (`sepconv1dbn`): VHDL              | –                         |

### Pooling and normalization layers

| Layer                 | FxP                                                            | Integer-only                                        | Integer-only MPQ                                    |
|-----------------------|----------------------------------------------------------------|-----------------------------------------------------|-----------------------------------------------------|
| MaxPool1d             | `MaxPooling1d`: Verilog (fused with `Conv1d` or serial module) | `MaxPooling1d` (`maxpooling`): VHDL                 | –                                                   |
| AvgPool1d (global)    | `AvgPooling1d`: Verilog (fused with `Conv1d` or serial module) | `AVGPooling1d` (`avgpooling1d`): VHDL               | –                                                   |
| AvgPool1d + Flatten   | –                                                              | `AVGPooling1dFlatten` (`avgpooling1dflatten`): VHDL | `AVGPooling1dFlatten` (`avgpooling1dflatten`): VHDL |
| Flatten (1d / 2d)     | `Flatten1d`: Verilog, `Flatten2d`: software                    | –                                                   | –                                                   |
| ArgMax (output stage) | `ArgMax`: Verilog                                              | –                                                   | –                                                   |
| BatchNorm1d           | –                                                              | `BatchNorm1d` (`batchnorm1d`): VHDL                 | `BatchNorm1d` (`batchnorm1d`): VHDL                 |
| LayerNorm1d           | –                                                              | `LayerNorm1d` (`layernorm1d`): software only        | –                                                   |

### Activation functions

| Layer                              | FxP                            | Integer-only                        | Integer-only MPQ               |
|------------------------------------|--------------------------------|-------------------------------------|--------------------------------|
| ReLU                               | `ReLU`: VHDL, Verilog          | `ReLU` (`relu`): VHDL               | `ReLU` (`relu`): VHDL          |
| LeakyReLU                          | `LeakyReLU`: VHDL, Verilog     | –                                   | –                              |
| LeakyReLU2 (slope as power of two) | `LeakyReLU2`: VHDL, Verilog    | –                                   | –                              |
| PReLU                              | `PReLU`: VHDL, Verilog         | –                                   | –                              |
| PReLU2 (slope as power of two)     | `PReLU2`: VHDL, Verilog        | –                                   | –                              |
| HardTanh                           | `HardTanh`: VHDL, Verilog      | `HardTanh` (`hardtanh`): VHDL       | –                              |
| HardSigmoid                        | `HardSigmoid`: VHDL, Verilog   | `HardSigmoid` (`hardsigmoid`): VHDL | –                              |
| Sigmoid (precomputed)              | `Sigmoid`: VHDL, Verilog       | –                                   | –                              |
| Tanh (precomputed)                 | `Tanh`: VHDL, Verilog          | –                                   | –                              |
| SiLU (precomputed)                 | `SiLU`: VHDL, Verilog          | –                                   | –                              |
| AdaptableSiLU (precomputed)        | `AdaptableSiLU`: VHDL, Verilog | –                                   | –                              |
| Softmax (look-up table)            | `Softmax`: Verilog             | `SoftmaxLUT` (`softmax`): VHDL      | `SoftmaxLUT` (`softmax`): VHDL |

### Arithmetic operations

| Layer                 | FxP | Integer-only                                | Integer-only MPQ                    |
|-----------------------|-----|---------------------------------------------|-------------------------------------|
| Addition              | –   | `Addition` (`addition`): VHDL               | `Addition` (`addition`): VHDL       |
| Concatenate           | –   | `Concatenate` (`concatenate`): VHDL         | –                                   |
| Element-wise product  | –   | `HadamardProduct` (`hadamardproduct`): VHDL | –                                   |
| Matrix multiplication | –   | `MatrixMulti` (`matrixmulti`): VHDL         | `MatrixMulti` (`matrixmulti`): VHDL |

### Recurrent layers

| Layer        | FxP                                                                                            | Integer-only                         | Integer-only MPQ |
|--------------|------------------------------------------------------------------------------------------------|--------------------------------------|------------------|
| LSTM cell    | –                                                                                              | `LSTMCell` (`lstmcell`): VHDL        | –                |
| LSTM network | `LSTMNetwork` with `FixedPointLSTMWithHardActivations`, from `nn.fixed_point.lstm.layer`: VHDL | –                                    | –                |
| GRU cell     | –                                                                                              | `GRUCell` (`grucell`): software only | –                |
| RNN layer    | –                                                                                              | `RNNLayer` (`rnnlayer`): VHDL        | –                |
| Stacked RNN  | –                                                                                              | `StackedRNN` (`stackedrnn`): VHDL    | –                |

### Attention and transformer blocks

| Layer                            | FxP | Integer-only                                                    | Integer-only MPQ                                                |
|----------------------------------|-----|-----------------------------------------------------------------|-----------------------------------------------------------------|
| Scaled dot-product attention     | –   | `ScaledDotProductAttention` (`scaleddotproductattention`): VHDL | `ScaledDotProductAttention` (`scaleddotproductattention`): VHDL |
| Multi-head attention             | –   | `MultiHeadAttention` (`mha`): VHDL                              | `MultiHeadAttention` (`mha`): VHDL                              |
| Feed-forward network             | –   | `FeedForwardNetwork` (`ffn`): VHDL                              | `FeedForwardNetwork` (`ffn`): VHDL                              |
| Feed-forward network (fused)     | –   | `FusedFeedForwardNetwork` (`fusedffn`): VHDL                    | –                                                               |
| Residual block                   | –   | `ResidualBlock` (`residualblock`): VHDL                         | –                                                               |
| Separable residual block         | –   | `SepResidualBlock` (`sepresidualblock`): VHDL                   | –                                                               |
| Separable residual block (fused) | –   | `SepResidualBlock` (`fusedsepresidualblock`): VHDL              | –                                                               |
| Encoder layer                    | –   | `EncoderLayer` (`encoderlayer`): VHDL                           | `EncoderLayer` (`encoderlayer`): VHDL                           |
| Encoder                          | –   | `Encoder` (`encoder`): software only                            | `Encoder` (`encoder`): software only                            |

### Containers

| Layer                                            | FxP                                                                                                                                         | Integer-only                        | Integer-only MPQ                  |
|--------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------|-----------------------------------|
| Sequential                                       | `Sequential`, from `elasticai.creator.nn`: VHDL; Verilog with the layers connected by address, see [below](#verilog-export-of-sequential)   | `Sequential` (`sequential`): VHDL   | `Sequential` (`sequential`): VHDL |
| MLP engine (all `Linear` layers on one MAC unit) | `Sequential.create_engine(name)`: Verilog (`MLP_ENGINE_ARRAY`, `MLP_ENGINE_BRAM`), same output interface as a `Sequential` network          | –                                   | –                                 |
| Identity                                         | `BufferedIdentity`, `BufferlessIdentity`, from `elasticai.creator.nn`: VHDL, Verilog (`identity`)                                           | –                                   | –                                 |

### Using `Sequential` for hardware

`elasticai.creator.nn.Sequential` can create a hardware design of a whole network:

* All its modules have to be layers of this library.
* `model(x)` runs the layers one after another, as in PyTorch.
* `create_design(name)` creates the designs of all layers. A layer is named by
  its class name and a counter per class (`linear_0`, `relu_0`, `linear_1`).
  The counters are shared with nested `Sequential` modules, so every name is
  used only once.
* `save_to(destination)` writes the files. The top-level entity gets the `name`
  given to `create_design`.
* Only linear chains of layers are supported. Skip and residual connections are
  not possible with this container.

#### Verilog export of `Sequential`

`save_to(destination, take_vhdl=False)` writes one folder for each layer, the
file `<name>.v` which connects them, and the modules which several layers use
(`MAC_CORE`, multipliers, BRAM) into the folder `shared`.

* **Interface of the network.** The top module has the parameters `BITWIDTH_IN`,
  `BITWIDTH_OUT`, `SIZE_INPUT`, `SIZE_OUTPUT` and `NUM_READ_OUT`, and the ports
  `CLK_SYS`, `RSTN`, `EN`, `DO_CALC`, `MOD_RDY`, `NEXT_RDY`, `ADR_IN`, `DATA_IN`,
  `ADR_OUT`, `DATA_OUT` and `DATA_VALID` (see below for the read port of the
  input values; the vector `VEC_IN` with all inputs, element 0 at the MSB, only
  if the first layer has no read port). The results are not an output vector: `ADR_OUT` has `NUM_READ_OUT`
  addresses of `$clog2(SIZE_OUTPUT + 1)` bits, `DATA_OUT` gives the `NUM_READ_OUT`
  results at these addresses in the same cycle. With `NUM_READ_OUT = SIZE_OUTPUT`
  and `ADR_OUT[k] = k` it is the vector of all results (element 0 at the MSB).
  `NUM_READ_OUT` is set by `save_to(..., num_read=...)` (default 1).
  The input is read by address like the input of a layer if the first layer reads by address (the usual case):
  the top module then has the parameter `NUM_READ_IN` (the lanes of the first layer) and the ports `ADR_IN` (output,
  `NUM_READ_IN` addresses of `$clog2(SIZE_INPUT + 1)` bits, address `a` is the slice `a` of the vector, i.e.
  element `SIZE_INPUT-1-a`) and `DATA_IN` (`NUM_READ_IN` values, combinational read), exactly the ports of a layer.
  Only a network which starts with a layer without read port gets the vector `VEC_IN` instead.
  The memory with the input values is outside of the network (for example the skeleton of the test environment,
  `src/elasticai/creator_plugins/skeleton/verilog/skeleton_network.v`).
* **Layers read by address.** `Linear`, the convolutions (`Conv1d` also with groups, pointwise and depthwise separable), the pooling layers, `ArgMax` and `Softmax`
  have no input vector. They put one address for each multiplier lane on
  `ADR_IN` and read the values on `DATA_IN`, which come from the result
  registers of the layer before (or from the input memory outside of the network for the first layer). The
  data is not copied. A layer which is read by the next one provides as many
  lanes as the next one has multipliers (`NUM_RD` = `NUM_MULT` of the next
  layer, `NUM_READ_OUT` for the last layer). Activation functions and `Flatten1d`
  are combinational, the top module creates one instance for each lane.
* **Control.** The rising edge of `DO_CALC` starts a run and goes to the first
  clocked layer. The `DATA_VALID` of each clocked layer is the `DO_CALC` of the
  next one, so `DATA_VALID` of the network is high with the results. The
  `MOD_RDY` of each clocked layer is the `NEXT_RDY` of the one before it, so
  `MOD_RDY` of the network is only high if all layers are ready. `DATA_VALID`
  is low while `EN` is low.
* **Interface in pictures.** The sketches below show the interface of the
  layers in the order of the data flow. Addresses run from the consumer to the
  producer, data from the producer to the consumer, and every read is
  combinational (the value is there in the cycle of the address).

  Network with the read ports (the memory of the input
  values is outside of the network, e.g. in the skeleton of the test environment):

  ```text
  +----------------------------------+
  | input memory (outside)           |
  +----------------------------------+
       ^ ADR_IN        | DATA_IN
       |               v
  +----------------------------------+
  | layer 1 (Linear, Conv1d, ...)    |  holds its results
  +----------------------------------+
       ^ ADR_IN        | DATA_OUT --> [ activation: A -> Q, per lane ]
       | (= ADR_OUT)   |                           |
       |               +---------------------------+ DATA_IN
  +----------------------------------+
  | layer 2                          |  holds its results
  +----------------------------------+
       ^ ADR_OUT       | DATA_OUT          (= ADR_OUT / DATA_OUT of the network)
       |               v
  +----------------------------------+
  | reader of the results            |
  +----------------------------------+
  ```

  Ports of a clocked layer:

  ```text
                  CLK_SYS   RSTN   EN
                     |        |     |
                     v        v     v
               +----------------------------+
   DO_CALC --> |                            | --> MOD_RDY
   NEXT_RDY -> |        clocked layer       | --> DATA_VALID
               |                            |
   ADR_IN  <-- |  reads its inputs          |
   DATA_IN --> |  (one address per lane)    |
               |                            |
   ADR_OUT --> |  provides its results      | --> DATA_OUT
               +----------------------------+
  ```

  `ADR_IN` has one address of `$clog2(SIZE_INPUT + 1)` bits for each lane
  (`NUM_MULT` of the layer), `DATA_IN` one value for each lane, lane `k` in the
  bits `[k*BITWIDTH +: BITWIDTH]`. `ADR_OUT` and `DATA_OUT` have `NUM_RD` words
  in the same way. Layers without clock (activation functions, `Flatten1d`) only
  have `A` and `Q` and work on the lanes of the read port.

  Address and element (example with four 8 bit values, element 0 at the MSB):

  ```text
  vector bits    [31:24]     [23:16]     [15:8]      [7:0]
  element        0           1           2           3
  address        3           2           1           0
  ```

  The address `a` is the slice `a` of the vector, i.e. the element
  `SIZE-1-a` of the software model. The skeleton of the test environment stores
  the value written to the SPI address `i` (element `i`) at the memory address
  `SIZE_INPUT-1-i`.

  Schematic waveform of a run (the number of cycles depends on the layer):

  ```text
  cycle        0    1    2    3    4    5    6    7    8    9
  CLK_SYS      ‾‾‾__‾‾‾__‾‾‾__‾‾‾__‾‾‾__‾‾‾__‾‾‾__‾‾‾__‾‾‾__‾‾‾__
  DO_CALC      _____‾‾‾‾‾________________________________________
  MOD_RDY      ‾‾‾‾‾‾‾‾‾‾______________________________‾‾‾‾‾‾‾‾‾‾
  ADR_IN       ----------|a0  |a1  |a2  -------------------------
  DATA_IN      ----------|d0  |d1  |d2  -------------------------
  DATA_VALID   ________________________________________‾‾‾‾‾‾‾‾‾‾
  ADR_OUT      ----------------------------------------|r0  |r1  
  DATA_OUT     ----------------------------------------|q0  |q1  
  ```

  `DO_CALC` starts the run, the layer puts one address per cycle on `ADR_IN`
  and gets the value in the same cycle. With `DATA_VALID` the results are
  valid, the next layer (or the reader) reads them with `ADR_OUT` and `DATA_OUT`.
* **Options of `save_to`.** `use_bram` (`Linear` and `Conv1d` keep their
  parameters in a BRAM), `use_lut_mult`, `num_mult` (one number or a list with one
  number for each layer with multipliers), `num_read` and `fuse_pooling` (a
  pooling after a `Conv1d` is part of it). See
  [Layers in Verilog](../../../docs/plugins/verilog_layers.md) for signals,
  data order and cycle counts.
* **Engine.** `create_engine(name, num_mult=..., use_bram=..., use_lut_mult=...)`
  computes all layers on a single MAC unit instead of one module for each layer
  (`MLP_ENGINE_ARRAY` / `MLP_ENGINE_BRAM`). Its output interface (`NUM_READ_OUT`,
  `ADR_OUT`, `DATA_OUT`) is the one of the network above, its input is the
  read port `ADR_IN` / `DATA_IN` with `num_mult` lanes, like the input of a layer.

For the example in the [main README](../../../README.md#using-sequential), the
VHDL export creates one directory for each layer and the file which connects them:

```text
build/
├── my_network.vhd
├── linear_0/
│   ├── linear_0.vhd
│   └── linear_0_rom.vhd
├── linear_1/
│   ├── linear_1.vhd
│   └── linear_1_rom.vhd
└── relu_0/
    └── relu_0.vhd
```

## Hardware plugins

Hardware building blocks live in
[`elasticai/creator_plugins`](../creator_plugins). Not every block belongs to a
layer above.

| Plugin                                                                                                                         | Language | Content                                                                                                                                                                                               |
|--------------------------------------------------------------------------------------------------------------------------------|----------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `act_func`                                                                                                                     | Verilog  | Activation functions, including precomputed scalar and look-up table                                                                                                                                  |
| `linear`                                                                                                                       | Verilog  | Linear layer with the weights as constants (`LINEAR_ARRAY`) or in a BRAM (`LINEAR_BRAM`), both also pipelined, see [Linear layers in Verilog](../../../docs/plugins/linear.md). Fixed-point converter |
| `conv1d`                                                                                                                       | Verilog  | 1D convolution layer with one MAC core (`CONV1D_ARRAY`, `CONV1D_BRAM`), also used for `BatchNormedConv1d`. With groups (`GROUPED_CONV1D_*`), pointwise (`POINTWISE_CONV1D_*`) and depthwise separable (`DWSEP_CONV1D_*`) |
| `pooling`                                                                                                                      | Verilog  | Flatten (combinational), serial max and average pooling and serial ArgMax (the pooling can also be part of `conv1d`)                                                                                                                              |
| `mac`, `mac_delta`                                                                                                             | Verilog  | Multiply-accumulate cores (`mac_core`, `mac_core_seq` with sequential multipliers), `mac_delta` with delta-compressed weights                                                                                                          |
| `multipliers`                                                                                                                  | Verilog  | DSP, LUT, Booth and Dadda multipliers                                                                                                                                                                 |
| `adders`                                                                                                                       | Verilog  | Half, full and ripple-carry adders                                                                                                                                                                    |
| `bram`                                                                                                                         | Verilog  | Single and dual port BRAM, LUT ROM                                                                                                                                                                    |
| `peripherie`                                                                                                                   | Verilog  | Measurement trigger                                                                                                                                                                                   |
| `combinatorial`, `grouped_filter`, `lutron`, `shift_register`, `skeleton`, `sliding_window`, `xnor_popcount_mac`, `middleware` | VHDL     | See the [plugin documentation](../../../docs/plugins/index.md) and the README files of the plugins                                                                                                    |
| `time_multiplexed_sequential`                                                                                                  | –        | Lowers sequential networks from the high-level to the low-level IR                                                                                                                                    |
| `quantized_grads`                                                                                                              | Python   | Emulates training with quantized gradients                                                                                                                                                            |

## Known limitations

- **`Sequential` and Verilog:** the top-level design for Verilog connects the layers
  in the order of the model (see [Layers in Verilog](../../../docs/plugins/verilog_layers.md)).
  It has the read port `ADR_IN`, `DATA_IN` for the inputs and `ADR_OUT`, `DATA_OUT` (the results are
  read by address, `NUM_READ_OUT` words per cycle, `num_read` of `save_to`, default 1).
  `save_to` takes `num_mult` (one number for all layers, or a list with one number
  for each `Linear` and `Conv1d` in the order of the model: a list which is too
  short is filled up with 1, entries which are too much are skipped), `use_bram`
  and `use_lut_mult`. The export raises a `NotImplementedError` if a layer has no
  Verilog export. Modules which several layers use, such as `MAC` and `MAC_CORE`,
  are written once into the folder `shared`.
- **`Sequential` with `Conv1d` and linear layers:** `Conv1d` uses channels and
  length, the linear layers expect one feature vector per sample. Put a
  `Flatten1d` between them. In hardware all buses use the order of
  `torch.flatten`.
- **Pooling layers:** `MaxPooling1d`, `AvgPooling1d`, `Flatten1d` and `ArgMax`
  only have a Verilog export. A pooling directly after a `Conv1d` is part of the
  convolution (any stride, `save_to(..., fuse_pooling=True)`, the default). With
  `fuse_pooling=False`, and for a pooling behind other layers, it is a serial
  module of its own (`MAXPOOLING1D`, `AVGPOOLING1D`). `ArgMax`
  is serial (one value per clock cycle) and only meant after a `Linear`, not for
  the output of a `Conv1d`.
- **FxP parameter export:** `Linear`, `BatchNormedLinear`, `Conv1d` and
  `BatchNormedConv1d` quantize weights and bias before the export.
  `FixedPointLSTMWithHardActivations` and `PReLU` cut their parameters towards
  zero instead, while `forward` rounds half up (`PReLU` rounds the slope down).
  Values which are not on the fixed-point grid can then differ by one step in
  hardware. Quantizing the parameters before the export avoids this.
- **Verilog `Linear`:** `num_mult` has to divide `in_features`, other values
  raise a `ValueError`.
- **Verilog `Conv1d`:** `num_mult` has to divide
  `in_channels / groups * kernel_size`, other values raise a `ValueError`.
  With `groups > 1` (grouped or depthwise convolution) the export writes
  `GROUPED_CONV1D_ARRAY` / `GROUPED_CONV1D_BRAM`, the weights have the shape
  `[out_channels][in_channels / groups][kernel_size]` as in PyTorch. The layer reads
  its input by address (`ADR_IN`, `DATA_IN`), the values have to stay stable
  during a run. See [Layers in Verilog](../../../docs/plugins/verilog_layers.md).
- **`Conv1d` export:** the VHDL export only supports a stride of 1 and one group. The hardware
  of `BatchNormedConv1d` does not support padding. Both raise a
  `NotImplementedError`.
- **`GRUCell`:** the export is not implemented, `create_design` returns `None`.
- **`LayerNorm1d`:** its design is not implemented.
- **Integer-only `Linear` in VHDL:** known bugs are tracked as expected
  failures in
  [`linear_simulation_test.py`](nn/integer/linear/linear_simulation_test.py):
  wrong ROM timing in the not parallelised design, and outputs which wrap around
  instead of saturating.
