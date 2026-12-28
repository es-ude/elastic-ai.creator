from pathlib import Path

import numpy as np
import pytest
from elasticai.fpga_testing import InterfaceRunner
from elasticai.fpga_testing.on_device import HardwareTestFixture

from elasticai.creator_plugins.mac.tests.mac_core_test import get_latency, model_mac

PATH_PLUGINS = Path(__file__).parents[2]
BITWIDTH_BUS = 16
SLOT = 1  # slot 0 is the echo of the template
CYCLES_SKELETON = 2  # registers of the skeleton for the start and the result


def build_testdata(
    bitwidth: int, num_params: int, num_runs: int = 40
) -> list[list[int]]:
    """Runs with bias, data and weights. The first two are at the limits, half of the
    others has small weights, otherwise most of the results are clamped"""
    limit = 2 ** (bitwidth - 1)
    size = (num_runs, 1 + 2 * num_params)
    data = np.random.default_rng(0).integers(-limit, limit, size=size)
    data[::2, 1 + num_params :] //= max(2, limit // 8)
    data[0], data[1] = -limit, limit - 1
    return data.tolist()


def mac_bench(
    device: InterfaceRunner,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    frac_bits: int,
    multiplier: str,
    data: list[list[int]],
) -> None:
    device.select_device_for_testing(SLOT)
    # The values of this skeleton are at the MSB of the data bus
    shift = BITWIDTH_BUS - bitwidth
    results, reference = [], []
    for bias, *values in data:
        inputs = [value << shift for value in (bias, *values)]
        [result] = device.run_inference(inputs, is_signed=True)
        results.append(result >> shift)
        reference.append(
            model_mac(
                bias=bias << frac_bits,
                weights=values[num_params:],
                data=values[:num_params],
                bitwidth=bitwidth,
                is_signed=True,
                bits_scale_dout=frac_bits,
            )
        )
    assert results == reference
    clock_cycles = device.get_dut_config(SLOT).clock_cycles
    assert clock_cycles == get_latency(num_params, num_mult) + CYCLES_SKELETON


@pytest.mark.hardware
@pytest.mark.parametrize(
    "bitwidth, num_params, num_mult, frac_bits, multiplier",
    [
        (8, 8, 1, 7, "mult_dsp_signed"),
        (8, 8, 1, 0, "mult_dsp_signed"),  # integers, most of the results are clamped
        (8, 7, 2, 7, "mult_dsp_signed"),  # last step with only one value
        (12, 16, 4, 9, "mult_dsp_signed"),
        (8, 16, 1, 5, "mult_lut_signed"),
        (8, 8, 2, 7, "mult_dadda_s8"),
        (6, 8, 4, 5, "mult_dadda_s6"),
    ],
)
def test_mac_is_bit_exact(
    hardware_test_fixture: HardwareTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    frac_bits: int,
    multiplier: str,
) -> None:
    """MAC_CORE in the skeleton of elasticAI.hw_measurements, compared with the model of
    the simulation. It needs the clock cycles which are checked in the simulation of the
    module (mac_core_test.py)"""
    srcs = [
        PATH_PLUGINS / "mac" / "verilog" / "mac_core.v",
        PATH_PLUGINS / "multipliers" / "verilog" / f"{multiplier}.v",
    ]
    if multiplier != "mult_dsp_signed":
        srcs += sorted((PATH_PLUGINS / "adders" / "verilog").glob("adder_*.v"))
    hardware_test_fixture.add_skeleton(
        "mac",
        {
            "BITWIDTH_IN": bitwidth,
            "NUM_PARAMS": num_params,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": frac_bits,
            "BITS_SCALE_DOUT": frac_bits,
        },
    ).add_srcs(*srcs)
    hardware_test_fixture.build()
    data = build_testdata(bitwidth, num_params)
    hardware_test_fixture.write({"data": data}).run(mac_bench)
