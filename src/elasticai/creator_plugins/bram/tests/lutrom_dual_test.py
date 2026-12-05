from random import randint

import cocotb
import pytest
from cocotb.triggers import Timer

from elasticai.creator.arithmetic import int_converter
from elasticai.creator.testing import CocotbTestFixture, eai_testbench
from elasticai.creator_plugins.bram.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def lutrom_read_dual(
    dut, bitwidth: int, num_parallel_a: int, num_parallel_b: int, ram: list, **_
) -> None:
    def expected(start: int, num_parallel: int) -> list[int]:
        return [
            ram[start + k] if start + k < len(ram) else 0 for k in range(num_parallel)
        ]

    def read(port, num_parallel: int) -> list[int]:
        bits = str(port.value)
        return [
            int(
                bits[(num_parallel - 1 - k) * bitwidth : (num_parallel - k) * bitwidth],
                2,
            )
            for k in range(num_parallel)
        ]

    num_words = (len(ram) + num_parallel_a - 1) // num_parallel_a
    dut.CLK_RAM.value = 0
    dut.EN.value = 0
    dut.ADR_A.value = 0
    dut.ADR_B.value = 0
    await Timer(1, unit="ns")
    assert read(dut.DOUT_A, num_parallel_a) == [0] * num_parallel_a
    assert read(dut.DOUT_B, num_parallel_b) == [0] * num_parallel_b

    dut.EN.value = 1
    for adr in range(len(ram)):
        word = adr % (num_words + 1)
        dut.ADR_A.value = word
        dut.ADR_B.value = len(ram) - 1 - adr
        await Timer(1, unit="ns")
        assert read(dut.DOUT_A, num_parallel_a) == expected(
            word * num_parallel_a, num_parallel_a
        ), f"ADR_A {word}"
        assert read(dut.DOUT_B, num_parallel_b) == expected(
            len(ram) - 1 - adr, num_parallel_b
        ), f"ADR_B {len(ram) - 1 - adr}"


@pytest.mark.simulation
@pytest.mark.parametrize("chunk_words", [4096, 4])
def test_build(cocotb_test_fixture: CocotbTestFixture, chunk_words: int) -> None:
    bitwidth, num_params, num_parallel_a, num_parallel_b = 6, 23, 4, 2
    conv = int_converter(total_bits=bitwidth, signed=False)
    data = [randint(0, 2**bitwidth - 1) for _ in range(num_params)]
    build_path = cocotb_test_fixture.get_artifact_dir() / "verilog"
    load_and_plugin(
        type="lutrom_dual_port",
        id="0",
        params={
            "BITWIDTH": bitwidth,
            "ROMWIDTH": num_params,
            "NUM_PARALLEL_A": num_parallel_a,
            "ALIGNED_A": 1,
            "NUM_PARALLEL_B": num_parallel_b,
            "ALIGNED_B": 0,
            "CHUNK_WORDS": chunk_words,
            "LUTROM_DATA": conv.integer_to_binary_string_array_verilog(data[::-1]),
        },
        packages=["bram"],
        path2save=build_path,
    )

    cocotb_test_fixture.write(
        {
            "bitwidth": bitwidth,
            "num_parallel_a": num_parallel_a,
            "num_parallel_b": num_parallel_b,
            "ram": data,
        }
    )
    cocotb_test_fixture.set_top_module_name("LUTROM_DUAL_PORT_0")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
