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
- [Structure of the project](#structure-of-the-project)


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
also create a hardware design of the whole network. All its modules have to be
layers of this library. The following example trains a small fixed-point network
and translates it to VHDL.

```python
import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear, MathOperations, ReLU

total_bits = 8
frac_bits = 4

model = Sequential(
    Linear(in_features=2, out_features=8, total_bits=total_bits, frac_bits=frac_bits),
    ReLU(total_bits=total_bits),
    Linear(in_features=8, out_features=1, total_bits=total_bits, frac_bits=frac_bits),
)

# 1. Train it like any PyTorch model. The inputs have to be fixed-point values.
fxp = MathOperations(
    FxpArithmetic(FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True))
)
torch.manual_seed(0)
inputs = fxp.quantize(torch.rand(256, 2) * 2 - 1)
targets = fxp.quantize(inputs.sum(dim=1, keepdim=True))

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(300):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    optimizer.step()

# 2. Put the parameters on the fixed-point grid, so the export uses exactly
#    the values of the forward pass.
model.eval()
with torch.no_grad():
    for parameter in model.parameters():
        parameter.copy_(fxp.quantize(parameter))
    print(model(inputs[:4]))

# 3. Create the design and write the VHDL files.
design = model.create_design("my_network")
design.save_to(OnDiskPath("build"))
```

The export creates one directory for each layer and the file which connects them:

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

How `Sequential` works:
* `model(x)` runs the layers one after another, as in PyTorch.
* `create_design(name)` creates the designs of all layers. A layer is named by
  its class name and a counter per class (`linear_0`, `relu_0`, `linear_1`).
* `save_to(destination)` writes the files. `name` is the name of the top-level
  VHDL/Verilog entity.
* Only linear chains of layers are supported. Skip and residual connections are
  not possible with this container.

```python
from pathlib import Path

first_layer = model[0]
first_layer.create_design("linear_0").save_to(Path("build_verilog"), take_vhdl=False)
```

Please check the [known limitations](src/elasticai/creator/README.md#known-limitations)
before you use the generated hardware.

## More examples and documentation
* [Minimal example with middleware](examples/minimal_example_FPGA_with_MiddlewareV2.py):
  translates a network to VHDL and generates a skeleton for the Elastic Node V5.
  You can use it to interface with your model on the FPGA via a C stub, see
  [elastic-ai.runtime.enV5](https://github.com/es-ude/elastic-ai.runtime.enV5).
* [MNIST example](examples/mnist.py)
* [Plugin system](docs/plugin-system.md) and [available plugins](docs/plugins/index.md)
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
See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.