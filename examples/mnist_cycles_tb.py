"""cocotb testbench of examples/mnist_table.py: counts the clock cycles of one inference of a network.

The result is written to cycles.json in the folder of the simulation."""

import json
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

MAX_CYCLES = 1_000_000
INFERENCES = 2


async def wait_for_level(dut, signal, level: int, cycles: int) -> int:
    for count in range(1, cycles + 1):
        await FallingEdge(dut.CLK_SYS)
        if signal.value == level:
            return count
    raise AssertionError(f"{signal._name} did not become {level}")


@cocotb.test()
async def cycles_tb(dut):
    """Clock edges from the edge which accepts DO_CALC until DATA_VALID is high again."""
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_CALC.value = 0
    dut.NEXT_RDY.value = 1
    dut.VEC_IN.value = 0
    dut.ADR_OUT.value = 0
    cocotb.start_soon(Clock(dut.CLK_SYS, 10, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)

    size = len(dut.VEC_IN.value)
    rng = random.Random(0)
    counts = []
    for _ in range(INFERENCES):
        await wait_for_level(dut, dut.MOD_RDY, 1, MAX_CYCLES)
        dut.VEC_IN.value = rng.getrandbits(size)
        dut.DO_CALC.value = 1
        await RisingEdge(dut.CLK_SYS)
        dut.DO_CALC.value = 0
        started = await wait_for_level(dut, dut.DATA_VALID, 0, MAX_CYCLES)
        finished = await wait_for_level(dut, dut.DATA_VALID, 1, MAX_CYCLES)
        counts.append(started + finished)
    assert len(set(counts)) == 1, counts
    with open("cycles.json", "w") as file:
        json.dump({"cycles": counts[0], "inferences": counts}, file)
