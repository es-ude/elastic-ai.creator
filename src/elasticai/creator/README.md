# Number formats and layers

This page gives an overview of the number formats and layers of
`elasticai.creator`. For installation and a first example see the
[main README](../../../README.md).

## Number formats

| Number format                       | Package          | Quantization                                                                                                                                                                            | Layers               | Hardware export      |
|-------------------------------------|------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------|----------------------|
| Fixed-point (FxP)                   | `nn.fixed_point` | One signed format, given by `total_bits` and `frac_bits`. Values are clamped and rounded down. The gradient passes straight through the rounding.                                       | yes                  | VHDL, partly Verilog |
| Integer-only                        | `nn.integer`     | Scale and zero point per quantized tensor, with `quant_bits` bits. Symmetric or asymmetric, signed or unsigned (`QParams`). After `precompute()`, `int_forward` computes with integers. | yes                  | VHDL                 |
| Integer-only, mixed precision (MPQ) | `nn.integer.MPQ` | Like integer-only. A layer either takes over the input parameters of the previous layer (`inheritance`) or requantizes to its own (`requantizer`).                                      | yes (subset)         | VHDL                 |
| Float with limited precision        | `nn.float`       | Given by `mantissa_bits` and `exponent_bits`.                                                                                                                                           | math operations only | none                 |
| Binary                              | `nn.binary`      | Values are -1 or +1 (sign, 0 gives +1). The gradient passes for inputs in [-1, 1].                                                                                                      | math operations only | none                 |

`nn.float` and `nn.binary` have no layers of their own. Their `MathOperations`
can be passed to the layers in [`base_modules`](base_modules) which accept an
`operations` or `math_operations` argument. Both packages are deprecated
candidates (removal up to discussion), as is `nn.fixed_point.mac`.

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

### Dense and convolution layers

| Layer                         | FxP                                | Integer-only                            | Integer-only MPQ          |
|-------------------------------|------------------------------------|-----------------------------------------|---------------------------|
| Linear                        | `Linear`: VHDL, Verilog            | `Linear` (`linear`): VHDL               | `Linear` (`linear`): VHDL |
| Linear + ReLU                 | –                                  | `LinearReLU` (`linearrelu`): VHDL       | –                         |
| Linear + BatchNorm1d          | `BatchNormedLinear`: VHDL, Verilog | –                                       | –                         |
| Conv1d                        | `Conv1d`: VHDL                     | `Conv1d` (`conv1d`): VHDL               | –                         |
| Conv1d + BatchNorm1d          | `BatchNormedConv1d`: software only | `Conv1dBN` (`conv1dbn`): VHDL           | –                         |
| DepthwiseConv1d               | –                                  | `DepthConv1d` (`depthconv1d`): VHDL     | –                         |
| PointwiseConv1d + BatchNorm1d | –                                  | `PointConv1dBN` (`pointconv1dbn`): VHDL | –                         |
| SeparableConv1d + BatchNorm1d | –                                  | `SepConv1dBN` (`sepconv1dbn`): VHDL     | –                         |

### Pooling and normalization layers

| Layer | FxP | Integer-only | Integer-only MPQ |
|---|---|---|---|
| MaxPool1d | – | `MaxPooling1d` (`maxpooling`): VHDL | – |
| AvgPool1d | – | `AVGPooling1d` (`avgpooling1d`): VHDL | – |
| AvgPool1d + Flatten | – | `AVGPooling1dFlatten` (`avgpooling1dflatten`): VHDL | `AVGPooling1dFlatten` (`avgpooling1dflatten`): VHDL |
| BatchNorm1d | – | `BatchNorm1d` (`batchnorm1d`): VHDL | `BatchNorm1d` (`batchnorm1d`): VHDL |
| LayerNorm1d | – | `LayerNorm1d` (`layernorm1d`): software only | – |

### Activation functions

| Layer | FxP | Integer-only | Integer-only MPQ |
|---|---|---|---|
| ReLU | `ReLU`: VHDL, Verilog | `ReLU` (`relu`): VHDL | `ReLU` (`relu`): VHDL |
| LeakyReLU | `LeakyReLU`: VHDL, Verilog | – | – |
| LeakyReLU2 (slope as power of two) | `LeakyReLU2`: VHDL, Verilog | – | – |
| PReLU | `PReLU`: VHDL, Verilog | – | – |
| PReLU2 (slope as power of two) | `PReLU2`: VHDL, Verilog | – | – |
| HardTanh | `HardTanh`: VHDL, Verilog | `HardTanh` (`hardtanh`): VHDL | – |
| HardSigmoid | `HardSigmoid`: VHDL, Verilog | `HardSigmoid` (`hardsigmoid`): VHDL | – |
| Sigmoid (precomputed) | `Sigmoid`: VHDL, Verilog | – | – |
| Tanh (precomputed) | `Tanh`: VHDL, Verilog | – | – |
| SiLU (precomputed) | `SiLU`: VHDL, Verilog | – | – |
| AdaptableSiLU (precomputed) | `AdaptableSiLU`: VHDL, Verilog | – | – |
| Softmax (look-up table) | – | `SoftmaxLUT` (`softmax`): VHDL | `SoftmaxLUT` (`softmax`): VHDL |

### Arithmetic operations

| Layer | FxP | Integer-only | Integer-only MPQ |
|---|---|---|---|
| Addition | – | `Addition` (`addition`): VHDL | `Addition` (`addition`): VHDL |
| Concatenate | – | `Concatenate` (`concatenate`): VHDL | – |
| Element-wise product | – | `HadamardProduct` (`hadamardproduct`): VHDL | – |
| Matrix multiplication | – | `MatrixMulti` (`matrixmulti`): VHDL | `MatrixMulti` (`matrixmulti`): VHDL |

### Recurrent layers

| Layer | FxP | Integer-only | Integer-only MPQ |
|---|---|---|---|
| LSTM cell | – | `LSTMCell` (`lstmcell`): VHDL | – |
| LSTM network | `LSTMNetwork` with `FixedPointLSTMWithHardActivations`, from `nn.fixed_point.lstm.layer`: VHDL | – | – |
| GRU cell | – | `GRUCell` (`grucell`): software only | – |
| RNN layer | – | `RNNLayer` (`rnnlayer`): VHDL | – |
| Stacked RNN | – | `StackedRNN` (`stackedrnn`): VHDL | – |

### Attention and transformer blocks

| Layer | FxP | Integer-only | Integer-only MPQ |
|---|---|---|---|
| Scaled dot-product attention | – | `ScaledDotProductAttention` (`scaleddotproductattention`): VHDL | `ScaledDotProductAttention` (`scaleddotproductattention`): VHDL |
| Multi-head attention | – | `MultiHeadAttention` (`mha`): VHDL | `MultiHeadAttention` (`mha`): VHDL |
| Feed-forward network | – | `FeedForwardNetwork` (`ffn`): VHDL | `FeedForwardNetwork` (`ffn`): VHDL |
| Feed-forward network (fused) | – | `FusedFeedForwardNetwork` (`fusedffn`): VHDL | – |
| Residual block | – | `ResidualBlock` (`residualblock`): VHDL | – |
| Separable residual block | – | `SepResidualBlock` (`sepresidualblock`): VHDL | – |
| Separable residual block (fused) | – | `SepResidualBlock` (`fusedsepresidualblock`): VHDL | – |
| Encoder layer | – | `EncoderLayer` (`encoderlayer`): VHDL | `EncoderLayer` (`encoderlayer`): VHDL |
| Encoder | – | `Encoder` (`encoder`): software only | `Encoder` (`encoder`): software only |

### Containers

| Layer | FxP | Integer-only | Integer-only MPQ |
|---|---|---|---|
| Sequential | `Sequential`, from `elasticai.creator.nn`: VHDL | `Sequential` (`sequential`): VHDL | `Sequential` (`sequential`): VHDL |
| Identity | `BufferedIdentity`, `BufferlessIdentity`, from `elasticai.creator.nn`: VHDL | – | – |

## Hardware plugins

Hardware building blocks live in
[`elasticai/creator_plugins`](../creator_plugins). Not every block belongs to a
layer above.

| Plugin                                                                                                       | Language | Content                                                                                            |
|--------------------------------------------------------------------------------------------------------------|----------|----------------------------------------------------------------------------------------------------|
| `act_func`                                                                                                   | Verilog  | Activation functions, including precomputed scalar and look-up table                               |
| `linear`                                                                                                     | Verilog  | Linear layer, also pipelined                                                                       |
| `mac`, `mac_delta`                                                                                           | Verilog  | Multiply-accumulate operators                                                                      |
| `multipliers`                                                                                                | Verilog  | DSP, LUT and Booth multipliers                                                                     |
| `adders`                                                                                                     | Verilog  | Ripple-carry adders                                                                                |
| `bram`                                                                                                       | Verilog  | Single and dual port BRAM, LUT ROM                                                                 |
| `peripherie`                                                                                                 | Verilog  | Measurement trigger                                                                                |
| `combinatorial`, `lutron`, `shift_register`, `skeleton`, `sliding_window`, `xnor_popcount_mac`, `middleware` | VHDL     | See the [plugin documentation](../../../docs/plugins/index.md) and the README files of the plugins |

## Known limitations

- **`Sequential` and Verilog:** `Sequential` only creates a top-level design for
  VHDL. Export Verilog layer by layer.
- **Verilog export path:** pass a `pathlib.Path` together with
  `take_vhdl=False`. With an `OnDiskPath` the files are written into a wrongly
  named directory.
- **FxP weight export:** `Linear` and `Conv1d` round the weights down in
  `forward`, but cut them towards zero for the export. Negative weights which
  are not on the fixed-point grid then differ by one step in hardware. Quantize
  the weights before the export, as in the example of the main README.
- **Verilog `Linear`:** the module does not elaborate with Icarus Verilog for
  `out_features=1`. `in_features` has to be divisible by `num_mult`, which is
  not checked. The accumulator can overflow for large weights and inputs.
- **`BatchNormedConv1d`:** `create_design` fails with a `RuntimeError`.
- **`GRUCell`:** its design refers to a template which is missing.
- **`LayerNorm1d`:** its design is not implemented.
- **Integer-only `Linear` in VHDL:** known bugs are tracked as expected
  failures in
  [`linear_simulation_test.py`](nn/integer/linear/linear_simulation_test.py):
  wrong ROM timing in the not parallelised design, and outputs which wrap around
  instead of saturating.
