from random import randint

import cocotb
import pytest
from cocotb.triggers import Timer

from elasticai.creator.arithmetic import int_arithmetic, int_converter
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins import bram
from elasticai.creator_plugins.bram.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def lutrom_read(
    dut,
    bitwidth: int,
    ram: list,
    num_parallel: int = 1,
    aligned: int = 0,
    **_,
) -> None:
    def expected(start: int) -> list[int]:
        return [
            ram[start + k] if start + k < len(ram) else 0 for k in range(num_parallel)
        ]

    def read() -> list[int]:
        bits = str(dut.DOUT.value)
        return [
            int(
                bits[(num_parallel - 1 - k) * bitwidth : (num_parallel - k) * bitwidth],
                2,
            )
            for k in range(num_parallel)
        ]

    num_words = (len(ram) + num_parallel - 1) // num_parallel
    addresses = range(num_words + 1) if aligned else range(len(ram))

    dut.CLK_RAM.value = 0
    dut.EN.value = 0
    dut.ADR.value = 0
    await Timer(1, unit="ns")
    assert read() == [0] * num_parallel

    dut.EN.value = 1
    for adr in addresses:
        dut.ADR.value = adr
        await Timer(1, unit="ns")
        start = adr * num_parallel if aligned else adr
        assert read() == expected(start), f"ADR {adr}"


@pytest.mark.simulation
def test_template(cocotb_test_fixture: CocotbTestFixture) -> None:
    cocotb_test_fixture.write({"bitwidth": 8, "ram": list(range(8))})
    cocotb_test_fixture.set_top_module_name("LUTROM_SINGLE")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(bram, "verilog/lutrom_single_port.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, num_params, num_parallel, aligned, chunk_words",
    [
        (6, 64, 1, 0, 4096),
        (8, 256, 1, 0, 4096),
        (6, 23, 4, 0, 4096),
        (6, 23, 4, 1, 4096),
        (5, 24, 3, 1, 4096),
        (6, 64, 1, 0, 16),
        (6, 23, 4, 0, 4),
        (6, 23, 4, 1, 2),
        (5, 24, 3, 1, 4),
    ],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_parallel: int,
    aligned: int,
    chunk_words: int,
) -> None:
    """Several values per access, word-wise or from any address, also beyond the end.

    With a small chunk_words the content is split into several chunks (also reads which reach
    into the next chunk).
    """
    arith = int_arithmetic(total_bits=bitwidth, signed=False)
    conv = int_converter(total_bits=bitwidth, signed=False)
    data = [
        randint(arith.minimum_as_integer, arith.maximum_as_integer)
        for _ in range(num_params)
    ]
    build_path = cocotb_test_fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="lutrom_single_port",
        id="0",
        params={
            "BITWIDTH": bitwidth,
            "ROMWIDTH": num_params,
            "NUM_PARALLEL": num_parallel,
            "ALIGNED": aligned,
            "CHUNK_WORDS": chunk_words,
            "LUTROM_DATA": conv.integer_to_binary_string_array_verilog(data[::-1]),
        },
        packages=["bram"],
        path2save=build_path,
    )

    cocotb_test_fixture.write({"ram": data})
    cocotb_test_fixture.set_top_module_name("LUTROM_SINGLE_PORT_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
