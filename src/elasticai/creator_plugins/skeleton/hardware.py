"""Running networks and layers on the elasticAI.env6-mini, for the tests with `hardware_test_fixture` of
elasticAI.hw_measurements and for own scripts. The input and output values are the ones of the software model:

```python
@pytest.mark.hardware
def test_network(hardware_test_fixture):
    network = HardwareNetwork(hardware_test_fixture, model, fxp)
    outputs, clock_cycles = network.run(inputs)
    assert torch.equal(outputs, model(inputs))
```

Without pytest: `HardwareNetwork(HardwareTestFixture(Path("build/my_network")), model, fxp)`.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import torch
from elasticai.fpga_testing import InterfaceRunner  # tach-ignore
from elasticai.fpga_testing.on_device import (  # tach-ignore
    Env6MiniBoard,
    HardwareTestFixture,
)

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import ArgMax
from elasticai.creator.nn.sequential.verilog_top import parse_modules
from elasticai.creator_plugins.skeleton.network_skeleton import (
    write_act_func_skeleton,
    write_network_skeleton,
)

SLOT = 1  # first added skeleton, slot 0 is the echo of the template
BITWIDTH_ADR, BITWIDTH_DATA = 14, 8


class Env6MiniNetworkBoard(Env6MiniBoard):
    """elasticAI.env6-mini with 14 bit address and 8 bit data (default: 6 and 16 bit), so networks with up to
    16384 input values are possible. A frame has 24 bit in both cases"""

    @contextmanager
    def connect(self) -> Generator[InterfaceRunner]:
        with super().connect() as runner:
            yield InterfaceRunner(
                runner._handler, bitwidth_adr=BITWIDTH_ADR, bitwidth_data=BITWIDTH_DATA
            )


class HardwareNetwork:
    """Network (Sequential, which starts with a layer that reads its inputs by address, e.g. Linear) on the FPGA"""

    def __init__(
        self,
        fixture: HardwareTestFixture,
        model: Sequential,
        fxp: FxpParams,
        *,
        use_bram: bool = True,
        num_mult: int = 1,
        use_lut_mult: bool = False,
    ) -> None:
        """Generates the design of the network and builds the bitstream

        :param fixture: Fixture of hw_measurements, which builds and flashes the design
        :param model: Network, a single layer is given as Sequential(layer)
        :param fxp: Number format of the input and output values
        :param use_bram: The parameters are kept in block RAM instead of logic cells
        :param num_mult: Number of parallel multipliers of each layer
        :param use_lut_mult: Multipliers in logic cells instead of DSP blocks
        """
        self._fixture = fixture
        self._fxp = FxpArithmetic(fxp)
        self._is_index = isinstance(list(model)[-1], ArgMax)
        design_dir = fixture.artifact_dir / "generated"
        model.create_design("hw_network").save_to(
            design_dir,
            take_vhdl=False,
            use_bram=use_bram,
            num_mult=num_mult,
            use_lut_mult=use_lut_mult,
        )
        [top] = parse_modules((design_dir / "hw_network.v").read_text())
        parameters = top.parameters
        self._num_outputs = parameters["SIZE_OUTPUT"]
        self._bitwidth_in = parameters["BITWIDTH_IN"]
        self._bitwidth_out = parameters["BITWIDTH_OUT"]
        write_network_skeleton(
            design_dir,
            top.name,
            size_input=parameters["SIZE_INPUT"],
            size_output=self._num_outputs,
            bitwidth_in=self._bitwidth_in,
            bitwidth_out=self._bitwidth_out,
            num_read_in=parameters["NUM_READ_IN"],
            out_signed=not self._is_index,
        )
        fixture.set_board(Env6MiniNetworkBoard())
        fixture.set_parameter("TEST_ENV_ADR_WIDTH", BITWIDTH_ADR)
        fixture.set_parameter("TEST_ENV_DATA_BITWIDTH", BITWIDTH_DATA)
        fixture.add_skeleton(design_dir).build()

    def run(
        self, inputs: torch.Tensor, progress: Callable[[int], None] = lambda _: None
    ) -> tuple[torch.Tensor, int]:
        """Flashes the design and calculates the outputs of all samples

        :param inputs: Input values of the samples (num_samples, ...), rounded to the number format
        :param progress: Called with the number of each finished sample
        :return: Output values (num_samples, num_outputs), with ArgMax as last layer the indices
            (num_samples), and the clock cycles of the last inference
        """
        codes = self._fxp.round_to_integer(inputs.detach().cpu().flatten(1))
        codes = codes.clamp(self._fxp.minimum_as_integer, self._fxp.maximum_as_integer)

        def bench(device: InterfaceRunner, **_: object) -> tuple[list[list[int]], int]:
            device.select_device_for_testing(SLOT)
            outputs = []
            for index, sample in enumerate(codes.int().tolist()):
                outputs.append(self._calculate(device, sample))
                progress(index + 1)
            return outputs, device.get_dut_config(SLOT).clock_cycles

        outputs, clock_cycles = self._fixture.run(bench)
        if self._is_index:
            return torch.tensor(outputs).flatten(), clock_cycles
        return self._fxp.as_rational(torch.tensor(outputs).float()), clock_cycles

    def _calculate(self, device: InterfaceRunner, sample: list[int]) -> list[int]:
        device.write_data(sample, bitwidth=self._bitwidth_in, is_signed=True)
        device.start()
        if not device.wait_until_ready().is_done:
            raise RuntimeError("The network has no result")
        return device.read_data(
            self._num_outputs,
            bitwidth=self._bitwidth_out,
            is_signed=not self._is_index,
        )


def add_act_funcs(
    fixture: HardwareTestFixture, act_funcs: dict[str, torch.nn.Module]
) -> None:
    """Adds activation functions to the design, each one gets its own slot (the first one SLOT) and calculates 64 values
    with one run

    :param fixture: Fixture of hw_measurements
    :param act_funcs: Name and layer of each activation function
    """
    for name, act_func in act_funcs.items():
        design_dir: Path = fixture.artifact_dir / "generated" / name
        act_func.create_design(name).save_to(design_dir, take_vhdl=False)
        [file] = design_dir.glob("*.v")
        [module] = parse_modules(file.read_text())
        write_act_func_skeleton(
            design_dir,
            module.name,
            bitwidth_in=module.parameters["BITWIDTH_IN"],
            bitwidth_out=module.parameters["BITWIDTH_OUT"],
        )
        fixture.add_skeleton(design_dir)


def set_random_parameters(
    model: torch.nn.Module, fxp: FxpParams, seed: int = 0
) -> None:
    """Random weights and bias for all layers. The weights get smaller with the number of inputs, otherwise most of
    the outputs would be clamped"""
    arithmetic = FxpArithmetic(fxp)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() > 1:
                limit = 2.0 / parameter[0].numel() ** 0.5
            else:
                limit = 0.5
            values = limit * (2 * torch.rand(parameter.shape, generator=generator) - 1)
            parameter.copy_(arithmetic.round_to_rational(values))


def random_inputs(
    fxp: FxpParams, shape: tuple[int, ...], seed: int = 0
) -> torch.Tensor:
    """Random values over the full range of the number format"""
    codes = torch.randint(
        fxp.minimum_as_integer,
        fxp.maximum_as_integer + 1,
        shape,
        generator=torch.Generator().manual_seed(seed),
    )
    return codes * fxp.minimum_step_as_rational
