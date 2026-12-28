import pytest
import torch
from elasticai.fpga_testing.on_device import HardwareTestFixture

from elasticai.creator.arithmetic import FxpParams
from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear
from elasticai.creator_plugins.linear.tests.linear_array_test import get_latency
from elasticai.creator_plugins.skeleton.hardware import (
    HardwareNetwork,
    random_inputs,
    set_random_parameters,
)

# Start of the layer (not counted in its simulation) and registers of the skeleton
CYCLES_SKELETON = 3


@pytest.mark.hardware
@pytest.mark.parametrize("use_bram", [False, True], ids=["array", "bram"])
@pytest.mark.parametrize(
    "total_bits, frac_bits, size_input, size_output, num_mult, use_lut_mult",
    [
        (6, 4, 8, 4, 1, True),
        (8, 6, 8, 1, 1, False),  # a single neuron
        (8, 6, 16, 8, 1, False),
        (8, 5, 16, 8, 4, False),
        (12, 9, 12, 6, 2, False),
    ],
)
def test_linear_is_bit_exact(
    hardware_test_fixture: HardwareTestFixture,
    total_bits: int,
    frac_bits: int,
    size_input: int,
    size_output: int,
    num_mult: int,
    use_lut_mult: bool,
    use_bram: bool,
) -> None:
    """Random weights and inputs, compared with the layer. It needs the clock cycles which
    are checked in the simulation of the module (linear_array_test.py)"""
    fxp = FxpParams(total_bits, frac_bits, signed=True)
    model = Sequential(
        Linear(
            total_bits=total_bits,
            frac_bits=frac_bits,
            in_features=size_input,
            out_features=size_output,
        )
    )
    set_random_parameters(model, fxp)
    inputs = random_inputs(fxp, (32, size_input))

    network = HardwareNetwork(
        hardware_test_fixture,
        model,
        fxp,
        use_bram=use_bram,
        num_mult=num_mult,
        use_lut_mult=use_lut_mult,
    )
    outputs, clock_cycles = network.run(inputs)
    with torch.no_grad():
        assert outputs.tolist() == model.eval()(inputs).tolist()
    expected = get_latency(size_input, size_output, num_mult) + CYCLES_SKELETON
    assert clock_cycles == expected
