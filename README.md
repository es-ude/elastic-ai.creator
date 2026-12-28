# elasticAI.creator

Design, train and compile neural networks optimized specifically for FPGAs.
Obtaining a final model is typically a three stage process.

* Design and train it using the quantized layers of the `elasticai.creator.nn` package.
* Translate the model to a hardware description in VHDL or Verilog.
* Synthesize the result with a third party tool, e.g. AMD/Xilinx Vivado (TM).

The layers support fixed-point and integer-only quantization. 
An overview of supported layers for each number format is available [here](src/elasticai/creator/README.md)

The project is part of the elasticAI ecosystem developed by the Intelligent Embedded Systems Lab of the University of Duisburg-Essen. 
For more details checkout the slides at [Research Gate](https://www.researchgate.net/publication/356372207_In-Situ_Artificial_Intelligence_for_Self-_Devices_The_Elastic_AI_Ecosystem_Tutorial).


## Table of contents

- [Install](#install)
- [Using Sequential](#using-sequential)
- [More examples and documentation](#more-examples-and-documentation)
- [Development](#development)


## Install

elasticAI.creator requires Python 3.12 or newer. You can install it as a dependency using pip:
```bash
python3 -m pip install "elasticai.creator"
```

On PyPi the latest tagged version is published.

Currently, we do not automatically pack and push the code to PyPi.
If you want to make sure to use the latest version from the main branch, you can install the ElasticAI.creator as a dependency via git:

```bash
python3 -m pip install git+https://github.com/es-ude/elastic-ai.creator.git@main
```


## Using Sequential

`elasticai.creator.nn.Sequential` works like `torch.nn.Sequential`, but it can
also create a hardware design of the whole network. The following example trains
a small fixed-point network and translates it to VHDL.

```python
from pathlib import Path

import torch

from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear, ReLU

total_bits = 8
frac_bits = 4

# 1. Build the Sequential
model = Sequential(
    Linear(in_features=2, out_features=8, total_bits=total_bits, frac_bits=frac_bits),
    ReLU(total_bits=total_bits),
    Linear(in_features=8, out_features=1, total_bits=total_bits, frac_bits=frac_bits),
)

# 2. Train and validate
...

# 3. Create the design and write the VHDL files.
design = model.create_design("my_network")
design.save_to(Path("build"), take_vhdl=True)
```

For Verilog use `take_vhdl=False`. The layers are connected by address: each layer reads the
result registers of the one before, and the network gives its results with `ADR_OUT` and
`DATA_OUT`:

```python
design.save_to(Path("build"), take_vhdl=False, num_mult=[2, 4], use_bram=True)
```

The [layer overview](src/elasticai/creator/README.md) lists all layers and describes
[how `Sequential` creates a design](src/elasticai/creator/README.md#using-sequential-for-hardware)
and its [Verilog interface](src/elasticai/creator/README.md#verilog-export-of-sequential).
Please check the [known limitations](src/elasticai/creator/README.md#known-limitations)
before you use the generated hardware.

## More examples and documentation
* [MNIST example](examples/mnist.py)
* [Plugin system](docs/plugin-system.md) and [available plugins](docs/plugins/index.md)
* [Layers in Verilog](docs/plugins/verilog_layers.md): interfaces, signals and waveforms of the
  sequential layers (Linear, Conv1d with and without groups, Softmax) and the combinational ones (activation functions, pooling)
* [Intermediate representation](docs/ir.md), [torch2ir](docs/torch2ir.md),
  [ir2vhdl](docs/ir2vhdl.md)
* [HDL generator](docs/hdl_generator.md)
* [Testing](docs/testing.md)


## Development

The project uses [uv](https://docs.astral.sh/uv/), and `devenv.nix` defines the
tasks of the project. Without devenv you can run the most important ones directly:

```bash
uv sync --all-packages
uv run pytest -m "not (simulation or slow or hardware or ghdl)"   # fast tests
uv run pytest -m "(simulation or slow or ghdl) and not hardware"  # slow tests
uv run ruff check
uv run mypy -p elasticai.creator
uv run ty check --config-file ty_config_for_ci.toml
```

The simulation tests need [GHDL](https://github.com/ghdl/ghdl) for VHDL and
[Icarus Verilog](https://github.com/steveicarus/iverilog) for Verilog.
The hardware tests on the elasticAI.env6-mini are started with `run_all_hardware_tests`, see
[skeleton plugin](src/elasticai/creator_plugins/skeleton/README.md#hardware-tests-on-the-elasticaienv6-mini).
See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.