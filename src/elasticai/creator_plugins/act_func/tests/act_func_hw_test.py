import numpy as np
import pytest
import torch
from elasticai.fpga_testing import InterfaceRunner
from elasticai.fpga_testing.on_device import HardwareTestFixture

import elasticai.creator.nn.fixed_point as nn_creator
from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator_plugins.skeleton.hardware import SLOT, add_act_funcs

PRECOMPUTED = {
    "sigmoid": nn_creator.Sigmoid,
    "tanh": nn_creator.Tanh,
    "silu": nn_creator.SiLU,
    "adaptable_silu": nn_creator.AdaptableSiLU,
}
NUM_STEPS = (16, 32, 64)
NUM_VALUES = 64  # values of one run
CYCLES_SKELETON = 2  # registers of the skeleton for the start and the result


def create_act_funcs(
    group: str, total_bits: int, frac_bits: int
) -> dict[str, torch.nn.Module]:
    """All activation functions of one design: "simple" are the ones without table, the
    other ones are precomputed with different step sizes. "lut" are all of them as table.
    With comparators they are larger, so each function (name as group) has its own design"""
    if group == "simple":
        return {
            "relu": nn_creator.ReLU(total_bits),
            "hard_tanh": nn_creator.HardTanh(total_bits, frac_bits),
            "hard_sigmoid": nn_creator.HardSigmoid(total_bits, frac_bits),
            "leaky_relu": nn_creator.LeakyReLU(
                total_bits, frac_bits, negative_slope=0.25
            ),
            "leaky_relu2": nn_creator.LeakyReLU2(total_bits, frac_bits, init=0.125),
            "prelu": nn_creator.PReLU(total_bits, frac_bits, init=0.375),
            "prelu2_half": nn_creator.PReLU2(total_bits, frac_bits, init=0.5),
            "prelu2_quarter": nn_creator.PReLU2(total_bits, frac_bits, init=0.25),
        }
    use_lut = group == "lut"
    return {
        f"{name}_{num_steps}": PRECOMPUTED[name](
            total_bits, frac_bits, num_steps=num_steps, use_lut=use_lut
        )
        for name in (PRECOMPUTED if use_lut else [group])
        for num_steps in NUM_STEPS
        if num_steps <= 2**total_bits
    }


def build_testdata(fxp: FxpArithmetic) -> list[int]:
    """All input values up to 8 bit, otherwise the limits, the values around zero and
    random ones"""
    minimum, maximum = fxp.minimum_as_integer, fxp.maximum_as_integer
    if fxp.total_bits <= 8:
        values = list(range(minimum, maximum + 1))
    else:
        rng = np.random.default_rng(0)
        random = rng.integers(minimum, maximum + 1, 4 * NUM_VALUES - 20)
        values = [minimum, minimum + 1, maximum - 1, maximum, *range(-8, 8), *random]
    return [int(value) for value in values]


def act_func_bench(
    device: InterfaceRunner,
    group: str,
    total_bits: int,
    frac_bits: int,
    data: list[int],
    reference: dict[str, list[int]],
) -> None:
    results, clock_cycles = {}, {}
    for slot, name in enumerate(reference, start=SLOT):
        device.select_device_for_testing(slot)
        results[name] = []
        for first in range(0, len(data), NUM_VALUES):
            results[name] += device.run_inference(
                data[first : first + NUM_VALUES], NUM_VALUES, is_signed=True
            )
        clock_cycles[name] = device.get_dut_config(slot).clock_cycles
    wrong = {
        name: [
            f"f({x}) = {found}, expected {expected}"
            for x, found, expected in zip(data, results[name], values, strict=True)
            if found != expected
        ]
        for name, values in reference.items()
    }
    assert not {name: values[:5] for name, values in wrong.items() if values}
    # One value is calculated in each clock cycle
    assert set(clock_cycles.values()) == {NUM_VALUES + CYCLES_SKELETON}


@pytest.mark.hardware
@pytest.mark.parametrize("total_bits, frac_bits", [(6, 4), (8, 5), (10, 7), (12, 9)])
@pytest.mark.parametrize("group", ["simple", "lut", *PRECOMPUTED])
def test_act_func_is_bit_exact(
    hardware_test_fixture: HardwareTestFixture,
    group: str,
    total_bits: int,
    frac_bits: int,
) -> None:
    """Each result is equal to the one of the layer. All functions of a group are in one
    design, each one in its own slot"""
    fxp = FxpArithmetic(FxpParams(total_bits, frac_bits, signed=True))
    act_funcs = create_act_funcs(group, total_bits, frac_bits)
    add_act_funcs(hardware_test_fixture, act_funcs)
    hardware_test_fixture.build()

    data = build_testdata(fxp)
    inputs = fxp.as_rational(torch.tensor(data, dtype=torch.float32))
    with torch.no_grad():
        reference = {
            name: fxp.round_to_integer(act_func.eval()(inputs)).int().tolist()
            for name, act_func in act_funcs.items()
        }
    hardware_test_fixture.write({"data": data, "reference": reference})
    hardware_test_fixture.run(act_func_bench)
