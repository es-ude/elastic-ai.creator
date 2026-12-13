from importlib.resources import files
from pathlib import Path

import cocotb
import numpy as np
import pytest
import torch
from cocotb.triggers import FallingEdge

from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator.testing.vector_wrapper import add_vector_input_wrapper
from elasticai.creator_plugins import act_func, bram, mac, mlp_engine, multipliers
from elasticai.creator_plugins.mlp_engine.model import sequential_parameters
from elasticai.creator_plugins.mlp_engine.src.mlp_engine import (
    bram_words,
    hardware_forward,
    num_params,
    tanh_steps,
)
from elasticai.creator_plugins.mlp_engine.utils import load_and_plugin

from .mlp_engine_array_test import (
    NETWORKS,
    TEMPLATE_PARAMS,
    random_values,
    run_testbench,
    write_testdata,
)


@cocotb.test()
@eai_testbench
async def mlp_engine_bram_tb(
    dut,
    bitwidth_in: int,
    bitwidth_out: int,
    data_in: list[list[int]],
    expected: list[list[int]],
    cycles: int,
    param_words: list[int],
    word_bits: int = 0,
    **_,
):
    async def write_parameters() -> None:
        for address, word in enumerate(param_words):
            await FallingEdge(dut.CLK_SYS)
            dut.PARAM_ADR.value = address
            dut.PARAM_DIN.value = word % 2 ** (word_bits or bitwidth_in)
            dut.PARAM_WE.value = 1
        await FallingEdge(dut.CLK_SYS)
        dut.PARAM_WE.value = 0

    dut.PARAM_WE.value = 0
    dut.PARAM_ADR.value = 0
    dut.PARAM_DIN.value = 0
    await run_testbench(
        dut,
        bitwidth_in,
        bitwidth_out,
        data_in,
        expected,
        cycles,
        setup=write_parameters if param_words else None,
    )


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    """The template with the parameters which mlp_engine_bram.v contains.

    BRAM_PATH is empty, so the parameters are written through the PARAM ports.
    It has one layer, so the activation of the act_func template is not used.
    """
    rng = np.random.default_rng(0)
    bitwidth, num_mult = 8, 4
    dimensions: list[int] = list(TEMPLATE_PARAMS["LAYER_DIMS"])
    memory = random_values(rng, bitwidth, num_params(dimensions))
    params = TEMPLATE_PARAMS | {"NUM_MULT": num_mult, "PARAMS": memory}
    data = [random_values(rng, bitwidth, 6) for _ in range(4)]
    write_testdata(cocotb_test_fixture, params, data)
    cocotb_test_fixture.write(
        {
            "param_words": bram_words(dimensions, memory, bitwidth, num_mult),
            "word_bits": bitwidth * num_mult,
        }
    )
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(mlp_engine, "verilog/mlp_engine_bram.v")
    cocotb_test_fixture.add_srcs_from_package(act_func, "verilog/precomputed_scalar.v")
    cocotb_test_fixture.add_srcs_from_package(bram, "verilog/bram_dual_port.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/mult_dsp_signed.v")
    cocotb_test_fixture.add_srcs_from_package(mac, "verilog/mac_core.v")
    add_vector_input_wrapper(
        cocotb_test_fixture,
        "MLP_ENGINE_BRAM",
        files=[Path(str(files(mlp_engine))) / "verilog/mlp_engine_bram.v"],
    )
    cocotb_test_fixture.run(params={}, defines={})


def build_and_run(
    fixture: CocotbTestFixture,
    params: dict,
    data: list[list[int]],
    use_lut_mult: bool = False,
    param_words: list[int] | None = None,
) -> None:
    """Preloads params["PARAMS"], param_words are written through the PARAM ports."""
    build_dir = fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="mlp_engine_bram",
        id="0",
        params=params,
        packages=["mlp_engine"],
        path2save=build_dir,
        use_lut_mult=use_lut_mult,
        bram_path="verilog/mlp_engine_bram_0_params.mem",
    )
    multiplier = "mult_lut_signed" if use_lut_mult else "mult_dsp_signed"
    adders = ["adder_full.v", "adder_half.v"] if use_lut_mult else []
    assert sorted(file.name for file in build_dir.glob("*.v")) == sorted(
        [
            f"{multiplier}.v",
            "bram_dual.v",
            "mac_core.v",
            "precomputed_scalar_0_act.v",
            "mlp_engine_bram_0.v",
        ]
        + adders
    )
    assert (build_dir / "mlp_engine_bram_0_params.mem").is_file()
    active = params if param_words is None else params | {"PARAMS": param_words}
    write_testdata(fixture, active, data)
    bits = params["BITWIDTH"]
    fixture.write(
        {
            "param_words": bram_words(
                params["LAYER_DIMS"], param_words, bits, params["NUM_MULT"]
            )
            if param_words
            else [],
            "word_bits": bits * params["NUM_MULT"],
        }
    )
    fixture.clear_srcs()
    fixture.add_srcs_from_artifact_dir(glob_pattern="verilog/*.v")
    add_vector_input_wrapper(fixture, "MLP_ENGINE_BRAM_0")
    fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "num_mult, overwrite", [(1, False), (2, False), (2, True), (4, False), (4, True)]
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture, num_mult: int, overwrite: bool
) -> None:
    """Three layers, activation also after the last one, the LUT multiplier.

    With overwrite the preloaded parameters are replaced through the PARAM ports.
    """
    dimensions = [7, 5, 6, 2]
    rng = np.random.default_rng(1)
    params = {
        "BITWIDTH": 6,
        "FRAC_WIDTH": 3,
        "ACC_WIDTH": 14,
        "NUM_MULT": num_mult,
        "LAYER_DIMS": dimensions,
        "PARAMS": random_values(rng, 4, num_params(dimensions)),
        "LAYER_ACT": [True, False, True],
        "ACT": tanh_steps(6, 3),
    }
    data = [random_values(rng, 6, dimensions[0]) for _ in range(5)]
    param_words = random_values(rng, 4, num_params(dimensions)) if overwrite else None
    build_and_run(
        cocotb_test_fixture,
        params,
        data,
        use_lut_mult=True,
        param_words=param_words,
    )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "network, num_mult",
    [("autoencoder_encoder", 2), ("relu_network", 2), ("relu_network", 4)],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture, network: str, num_mult: int
) -> None:
    torch.manual_seed(2)
    sequential = NETWORKS[network]()
    with torch.no_grad():
        for parameter in sequential.parameters():
            parameter.uniform_(-1.0, 1.0)
    params = sequential_parameters(sequential, num_mult=num_mult)
    rng = np.random.default_rng(3)
    bits = params["BITWIDTH"]
    data = [random_values(rng, bits, params["LAYER_DIMS"][0]) for _ in range(4)]
    outputs = [hardware_forward(params, d) for d in data]
    assert len({v for row in outputs for v in row}) > 2
    build_and_run(cocotb_test_fixture, params, data)
