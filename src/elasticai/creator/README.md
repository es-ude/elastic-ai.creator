# Number formats and layers

This page gives an overview of the number formats and layers of
`elasticai.creator`. For installation and a first example see the
[main README](../../../README.md).

## Number formats

| Number format                       | Package          | Quantization                                                                                                                                                                                                                                            | Layers               | Hardware export  |
|-------------------------------------|------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------|------------------|
| Fixed-point (FxP)                   | `nn.fixed_point` | One signed format, given by `total_bits` and `frac_bits`. Values are clamped and rounded half up. `HardSigmoid`, `LeakyReLU`, `LeakyReLU2`, `PReLU` and `PReLU2` round down, as their hardware does. The gradient passes straight through the rounding. | yes                  | VHDL, Verilog    |
| Integer-only                        | `nn.integer`     | Scale and zero point per quantized tensor, with `quant_bits` bits. Symmetric or asymmetric, signed or unsigned (`QParams`). After `precompute()`, `int_forward` computes with integers.                                                                 | yes                  | VHDL             |
| Integer-only, mixed precision (MPQ) | `nn.integer.MPQ` | Like integer-only. A layer either takes over the input parameters of the previous layer (`inheritance`) or requantizes to its own (`requantizer`).                                                                                                      | yes (subset)         | VHDL             |
| Binary                              | `nn.binary`      | Values are -1 or +1 (sign, 0 gives +1). The gradient passes for inputs in [-1, 1].                                                                                                                                                                      | math operations only | none             |

`nn.binary` has no layers of its own. Its `MathOperations` can be passed to the
layers in [`base_modules`](base_modules) which accept an `operations` or
`math_operations` argument. The package is a deprecated candidate (removal up to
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

| Layer                         | FxP                                | Integer-only                            | Integer-only MPQ          |
|-------------------------------|------------------------------------|-----------------------------------------|---------------------------|
| Linear                        | `Linear`: VHDL, Verilog            | `Linear` (`linear`): VHDL               | `Linear` (`linear`): VHDL |
| Linear + BatchNorm1d          | `BatchNormedLinear`: VHDL, Verilog | –                                       | –                         |
| Conv1d                        | `Conv1d`: VHDL, Verilog            | `Conv1d` (`conv1d`): VHDL               | –                         |
| Conv1d + BatchNorm1d          | `BatchNormedConv1d`: VHDL, Verilog | `Conv1dBN` (`conv1dbn`): VHDL           | –                         |
| Conv2d                        | `Conv2d`: software only            | –                                       | –                         |
| DepthwiseConv1d               | –                                  | `DepthConv1d` (`depthconv1d`): VHDL     | –                         |
| PointwiseConv1d + BatchNorm1d | –                                  | `PointConv1dBN` (`pointconv1dbn`): VHDL | –                         |
| SeparableConv1d + BatchNorm1d | –                                  | `SepConv1dBN` (`sepconv1dbn`): VHDL     | –                         |

### Pooling and normalization layers
For FxP, the BatchNorm1d are already folded into the Linear and Convolution layers.

| Layer                 | FxP                           | Integer-only                                        | Integer-only MPQ                                    |
|-----------------------|-------------------------------|-----------------------------------------------------|-----------------------------------------------------|
| MaxPool1d             | `MaxPooling1d`: Verilog       | `MaxPooling1d` (`maxpooling`): VHDL                 | –                                                   |
| MaxPool2d             | `MaxPooling2d`: software only | –                                                   | –                                                   |
| AvgPool1d (global)    | `AvgPooling1d`: Verilog       | `AVGPooling1d` (`avgpooling1d`): VHDL               | –                                                   |
| AvgPool1d + Flatten   | –                             | `AVGPooling1dFlatten` (`avgpooling1dflatten`): VHDL | `AVGPooling1dFlatten` (`avgpooling1dflatten`): VHDL |
| Flatten               | `Flatten1d`: Verilog          | –                                                   | –                                                   |
| ArgMax (output stage) | `ArgMax`: Verilog             | –                                                   | –                                                   |
| BatchNorm1d           | –                             | `BatchNorm1d` (`batchnorm1d`): VHDL                 | `BatchNorm1d` (`batchnorm1d`): VHDL                 |
| LayerNorm1d           | –                             | `LayerNorm1d` (`layernorm1d`): software only        | –                                                   |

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
For FxP, the `MathOperation` class includes these operations.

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

| Layer      | FxP                                                                                             | Integer-only                      | Integer-only MPQ                  |
|------------|-------------------------------------------------------------------------------------------------|-----------------------------------|-----------------------------------|
| Sequential | `Sequential`, from `elasticai.creator.nn`: VHDL; Verilog without connections between the layers | `Sequential` (`sequential`): VHDL | `Sequential` (`sequential`): VHDL |
| Identity   | `BufferedIdentity`, `BufferlessIdentity`, from `elasticai.creator.nn`: VHDL                     | –                                 | –                                 |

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
| `linear`                                                                                                                       | Verilog  | Linear layer with the weights as constants (`LINEAR_ARRAY`) or in a BRAM (`LINEAR_BRAM`), both also pipelined, see [Layers in Verilog](../../../docs/plugins/verilog_layers.md). Fixed-point converter |
| `conv1d`                                                                                                                       | Verilog  | 1D convolution layer with one MAC core (`CONV1D`), also used for `BatchNormedConv1d`                                                                                                                  |
| `pooling`                                                                                                                      | Verilog  | Combinational max pooling, global average pooling, flatten and ArgMax                                                                                                                                 |
| `softmax`                                                                                                                      | Verilog  | Softmax with precomputed look-up tables and a multiplier                                                                                                                                              |
| `mac`, `mac_delta`                                                                                                             | Verilog  | Multiply-accumulate operators for arrays and BRAM, `mac_delta` with delta-compressed weights                                                                                                          |
| `multipliers`                                                                                                                  | Verilog  | DSP, LUT, Booth and Dadda multipliers                                                                                                                                                                 |
| `adders`                                                                                                                       | Verilog  | Half, full and ripple-carry adders                                                                                                                                                                    |
| `bram`                                                                                                                         | Verilog  | Single and dual port BRAM, LUT ROM                                                                                                                                                                    |
| `peripherie`                                                                                                                   | Verilog  | Measurement trigger                                                                                                                                                                                   |
| `combinatorial`, `grouped_filter`, `lutron`, `shift_register`, `skeleton`, `sliding_window`, `xnor_popcount_mac`, `middleware` | VHDL     | See the [plugin documentation](../../../docs/plugins/index.md) and the README files of the plugins                                                                                                    |
| `time_multiplexed_sequential`                                                                                                  | –        | Lowers sequential networks from the high-level to the low-level IR                                                                                                                                    |
| `quantized_grads`                                                                                                              | Python   | Emulates training with quantized gradients                                                                                                                                                            |

## Known limitations

- **`Sequential` and Verilog:** the top-level design for Verilog only provides
  the ports of `LINEAR_ARRAY`, with the parameters `BITWIDTH_IN` and
  `BITWIDTH_OUT`. The layers are not connected yet. `num_mult` and
  `use_bram` cannot be set through `Sequential`. The export raises a
  `NotImplementedError` if a layer has no Verilog export. Modules which several
  linear and convolution layers use, such as `MAC` and `MAC_CORE`, are written
  once into the folder `shared`.
- **`Sequential` with `Conv1d` and linear layers:** `Conv1d` uses channels and
  length, the linear layers expect one feature vector per sample. Put a
  `Flatten1d` between them. In hardware all buses use the order of
  `torch.flatten`.
- **Pooling layers:** `MaxPooling1d`, `AvgPooling1d`, `Flatten1d` and `ArgMax`
  only have a Verilog export. `ArgMax` is only meant after a `Linear`, not for
  the output of a `Conv1d`.
- **FxP `Softmax`:** only has a Verilog export. The output is rounded down.
  `exp_frac_bits` and `recip_addr_bits` set the size of the tables.
- **FxP parameter export:** `Linear`, `BatchNormedLinear`, `Conv1d` and
  `BatchNormedConv1d` quantize weights and bias before the export.
  `FixedPointLSTMWithHardActivations` and `PReLU` cut their parameters towards
  zero instead, while `forward` rounds half up (`PReLU` rounds the slope down).
  Values which are not on the fixed-point grid can then differ by one step in
  hardware. Quantizing the parameters before the export avoids this.
- **Verilog `Linear`:** `num_mult` has to divide `in_features`, and
  `use_bram=True` only supports 1 or 2. Other values raise a `ValueError`.
- **Verilog `Conv1d`:** `num_mult` has to divide
  `in_channels * kernel_size`, other values raise a `ValueError`. `DATA_IN` has
  to be stable during a run.
- **`Conv1d` export:** the VHDL export only supports a stride of 1. The hardware
  of `BatchNormedConv1d` does not support padding. Both raise a
  `NotImplementedError`.
- **`GRUCell`:** the export is not implemented, `create_design` returns `None`.
- **`LayerNorm1d`:** its design is not implemented.
- **Integer-only `Linear` in VHDL:** known bugs are tracked as expected
  failures in
  [`linear_simulation_test.py`](nn/integer/linear/linear_simulation_test.py):
  wrong ROM timing in the not parallelised design, and outputs which wrap around
  instead of saturating.
