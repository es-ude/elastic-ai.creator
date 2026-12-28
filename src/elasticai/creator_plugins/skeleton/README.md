# Skeleton

**Translation Stage**: *low level ir* to *vhdl*

This skeleton implementation is the middleware-facing top-level adapter for inference. The current architecture is controller-led and frame-oriented:

1. `skeleton` handles the middleware/SPI protocol.
2. `skeleton_inference_controller` orchestrates input buffering, network execution, and output readback.
3. `skeleton_frame_ingress` accepts input bytes and streams logical samples into the controller.
4. `skeleton_network_runner` feeds the network and captures its outputs.

## Generics

When creating a new skeleton instance, set the following generic parameters:

| name | type | meaning |
|---|---|---|
| `DATA_IN_WIDTH` | `int` | Number of bits per input sample |
| `DATA_IN_DEPTH` | `int` | Number of input samples |
| `DATA_OUT_WIDTH` | `int` | Number of bits per output sample |
| `DATA_OUT_DEPTH` | `int` | Number of output samples |

These parameters determine the logical width and depth of the internal buffers and the external byte-addressable transport.

## Padding Behaviour

Input and output transport data are byte-aligned. Logical samples remain `DATA_IN_WIDTH` / `DATA_OUT_WIDTH` wide inside the inference path, while the middleware-facing storage is padded to the next whole byte.

## Network Interface

The network is expected to follow the same port contract used by the `shift_register` plugin:

```vhdl
--8<-- "src/elasticai/creator_plugins/skeleton/vhdl/skeleton.vhd:11:38"
```

### Current Scope

The implementation currently supports frame ingress only. Streaming ingress is planned separately.

### Example

For a 1d-cnn processing a time series with three input channels, twelve bits per input channel and time step, and a total of 120 time steps, set `DATA_IN_WIDTH=12` and `DATA_IN_DEPTH=3*120`. The middleware stores transport bytes, while the inference path consumes logical samples at width `DATA_IN_WIDTH` and produces byte-padded output for readback.



## Hardware Function ID 

The `HW_FUNCTION_ID` uniquely identifies a hw design. It is set in the
skeleton hardware module (hence the name). The skeleton id is 16 byte
long. To ensure uniqueness the id is obtained by running blake2b on all
files except for the skeleton_pkg itself. This way equal hw designs will
always have an equal id, while being able to tell different designs
apart.

The algorithm is basically as follows

    file_digests := []
    FOR file in files
        file_digests.append(hash(file))
    END FOR
    file_digests := sort(file_hashes)
    skeleton_id := hash(file_digests)

The hash of a VHDL file (`.vhd`, `.vhdl`) ignores comments and white space, so the id stays the same
if only comments or the formatting of a file change. Other files are hashed as they are.

### Hw Function ID in VHDL

In VHDL we include the hardware function id as a constant from a package
called `skeleton_pkg`.

## Verilog skeleton for networks

`verilog/skeleton_network.v` (`SKELETON_NETWORK`) operates a generated Verilog network or an MLP engine in the test
environment (`test_dut.v`) of [elasticAI.hw_measurements](https://github.com/es-ude/elastic-ai.hw-measurements). It has
the interface of all skeletons there: the test environment delivers status, clock cycles, number of results, header and
ID. The skeleton instantiates the network, holds the input values in a distributed RAM and buffers the output values.

```python
from elasticai.creator_plugins.skeleton.network_skeleton import write_network_skeleton

model.create_design("my_network").save_to(build_dir, take_vhdl=False)
write_network_skeleton(
    build_dir, "MY_NETWORK", size_input=196, size_output=10, bitwidth_in=8, bitwidth_out=8
)
```

The network has to read its input values by address (`ADR_IN`, `DATA_IN`), which is the case if its first layer does.

| Access | Address | Content |
|---|---|---|
| Write | `i*WORDS_IN + k` | word *k* of input value *i* |
| Read | `i*WORDS_OUT + k` | word *k* of output value *i* |

A value which is wider than the data bus takes several addresses, the lowest word first. The stop command resets the
network, the input values are kept.

### Hash of the network

`VerilogHwFunctionIdUpdater` in `hw_function_id.py` calculates a 64 bit hash of the Verilog files of the
generated network (`calculate_verilog_hash`) and writes it into the line
`localparam [63:0] SKELETON_ID = 64'h...;` of the skeleton. `write_network_skeleton` does this automatically.
Comments and white space of the files are not part of the hash, the relative paths of the files are. The skeleton
itself (and, with `file_filter`, the files of the board) is not part of it. The host reads the ID with the header.

## Verilog skeleton for a ROM

`verilog/skeleton_rom.v` (`SKELETON_ROM`) reads a generated `lutrom_single_port` with one value per address. It needs no
start: value *i* has the read address `i*WORDS`.

```python
from elasticai.creator_plugins.skeleton.network_skeleton import write_rom_skeleton

write_rom_skeleton(build_dir, "LUTROM_SINGLE_PORT_0", size=64, bitwidth=8)
```

## Hardware tests on the elasticAI.env6-mini

`hardware.py` generates the design of a network, builds it with Yosys and nextpnr, flashes it and calculates the outputs on
the board. Together with `hardware_test_fixture` of elasticAI.hw_measurements this is a hardware test:

```python
import pytest
import torch

from elasticai.creator_plugins.skeleton.hardware import HardwareNetwork


@pytest.mark.hardware
def test_network(hardware_test_fixture):
    network = HardwareNetwork(hardware_test_fixture, model, fxp)  # model: Sequential, fxp: FxpParams
    outputs, clock_cycles = network.run(inputs)
    assert torch.equal(outputs, model(inputs))
```

The first layer has to read its inputs by address (e.g. `Linear`, `Conv1d`). `add_act_funcs()` adds activation functions
to a design, each one with its own slot (`verilog/skeleton_act_func.v`). `examples/mnist.py --hardware` classifies test
images on the board.

The tests are started with `run_all_hardware_tests` (devenv). Without devenv the tests and the example need Python 3.13 or
newer:

```bash
uv run --isolated --all-packages --python 3.13 --group hardware python -m pytest -m hardware
uv run --isolated --python 3.13 --group hardware python examples/mnist.py --hardware
```

The API of the board is in the folder `wheels`. For a new version copy its build (`uv build` in `2_api` of
elasticai.runtime.ENv6mini) into it, change the name of the file in `pyproject.toml` and run `uv lock`.

Tests without a connected board are skipped. The designs and reports are saved in `build_hw`.

## Test on the device

`device_cases.py` contains the test cases for `run_embedded_test` of elasticAI.hw_measurements. The integer values are the
codes of the design. The package is not on PyPI: `uv add "elasticai-hw-measurements @ git+https://github.com/es-ude/elastic-ai.hw-measurements.git"`.

```python
from functools import partial

from elasticai.creator_plugins.skeleton.device_cases import NetworkCase, RomCase
from elasticai.fpga_testing import run_embedded_test
from elasticai.fpga_testing.definitions import ConfigurationID

run_embedded_test(
    device=DeviceEnv5,  # host file of copy_design_files()
    cases={
        ConfigurationID.NeuralNetworks: partial(NetworkCase, samples=samples, reference=reference),
        ConfigurationID.ROM_LUT: partial(RomCase, reference=content),
    },
)
```

## HW accelerator meta description 

```toml
--8<-- "src/elasticai/creator_plugins/skeleton/meta.toml"
```
