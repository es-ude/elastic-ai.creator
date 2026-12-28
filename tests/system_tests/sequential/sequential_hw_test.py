import numpy as np
import pytest
import torch
from elasticai.fpga_testing.on_device import HardwareTestFixture

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn import Sequential
from elasticai.creator.nn.fixed_point import Linear
from elasticai.creator_plugins.linear.tests.linear_array_test import get_latency
from elasticai.creator_plugins.skeleton.hardware import (
    HardwareNetwork,
    random_inputs,
    set_random_parameters,
)
from tests.system_tests.sequential.hardware_chain_test import (
    INPUT_SHAPE,
    create_activation,
    create_model,
)

BITWIDTH, FRAC_BITS = 8, 5
CYCLES_BETWEEN_LAYERS = 2  # start of a layer with the result of the one before
CYCLES_SKELETON = 3  # start of the first layer and registers of the skeleton


@pytest.mark.hardware
@pytest.mark.parametrize("num_mult", [1, 2])
@pytest.mark.parametrize("activation", ["relu", "hardtanh", "prelu", "sigmoid"])
def test_sequential_is_bit_exact(
    hardware_test_fixture: HardwareTestFixture, activation: str, num_mult: int
) -> None:
    """Linear layers and activation functions with random weights and inputs. It needs the
    clock cycles which are checked in the simulation of the layers (linear_array_test.py)"""
    fxp = FxpParams(BITWIDTH, FRAC_BITS, signed=True)
    sizes = (12, 8, 4)  # the multipliers have to fit in the eight DSP blocks
    layers: list = []
    for size_input, size_output in zip(sizes[:-1], sizes[1:]):
        layers.append(Linear(BITWIDTH, FRAC_BITS, size_input, size_output))
        layers.append(create_activation(activation, FRAC_BITS))
    model = Sequential(*layers[:-1])
    set_random_parameters(model, fxp)
    inputs = random_inputs(fxp, (32, sizes[0]))

    network = HardwareNetwork(hardware_test_fixture, model, fxp, num_mult=num_mult)
    outputs, clock_cycles = network.run(inputs)
    with torch.no_grad():
        assert outputs.tolist() == model.eval()(inputs).tolist()
    # The layers are calculated one after the other, the activation functions need no clock cycle
    latencies = [
        get_latency(size_input, size_output, num_mult)
        for size_input, size_output in zip(sizes[:-1], sizes[1:])
    ]
    cycles_start = CYCLES_BETWEEN_LAYERS * (len(latencies) - 1)
    assert clock_cycles == sum(latencies) + cycles_start + CYCLES_SKELETON


@pytest.mark.hardware
def test_network_is_bit_exact(hardware_test_fixture: HardwareTestFixture) -> None:
    """Complete classifier: two convolutions, pooling, two linear layers and ArgMax"""
    fxp = FxpParams(BITWIDTH, FRAC_BITS, signed=True)
    rng = np.random.default_rng(FRAC_BITS)
    model = create_model("prelu", FxpArithmetic(fxp), rng).eval()
    inputs = random_inputs(fxp, (32, *INPUT_SHAPE))
    with torch.no_grad():
        expected = model(inputs)
    assert len(expected.unique()) > 1

    outputs, _ = HardwareNetwork(hardware_test_fixture, model, fxp).run(inputs)
    assert outputs.tolist() == expected.tolist()
