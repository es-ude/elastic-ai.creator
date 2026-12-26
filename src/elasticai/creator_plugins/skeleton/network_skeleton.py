import re
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

from elasticai.creator_plugins.skeleton.hw_function_id import (
    VerilogHwFunctionIdUpdater,
)

SKELETON_FILE = "skeleton_network.v"
SKELETON_ROM_FILE = "skeleton_rom.v"


def write_network_skeleton(
    build_dir: Path,
    network: str,
    *,
    size_input: int,
    size_output: int,
    bitwidth_in: int,
    bitwidth_out: int,
    num_read_in: int = 1,
    out_signed: bool = True,
    file_filter: Callable[[Path], bool] = lambda file: True,
) -> Path:
    """Writes the Verilog skeleton for a generated network into the folder of the network.

    The skeleton instantiates the network and has the interface of the test environment of
    elasticAI.hw_measurements (test_dut.v). Call it after all files of the network are
    generated, because their hash is written into the skeleton (SKELETON_ID).

    :param build_dir: Folder with the Verilog files of the network
    :param network: Name of the top module of the network. It has to read its input values by
        address (ports ADR_IN and DATA_IN)
    :param size_input: Number of input values
    :param size_output: Number of output values
    :param bitwidth_in: Bitwidth of each input value
    :param bitwidth_out: Bitwidth of each output value
    :param num_read_in: Number of values which the first layer reads per cycle
    :param out_signed: False for unsigned output values, e.g. the index of ArgMax
    :param file_filter: Returns False for the files of `build_dir` which are not part of the
        network (e.g. the files of the board)
    :return: Path of the skeleton
    """
    parameters = {
        "SIZE_INPUT": size_input,
        "SIZE_OUTPUT": size_output,
        "BITWIDTH_IN": bitwidth_in,
        "BITWIDTH_OUT": bitwidth_out,
        "NUM_READ_IN": num_read_in,
        "OUT_SIGNED": int(out_signed),
    }
    return _write_skeleton(
        SKELETON_FILE,
        build_dir,
        ("NETWORK_TOP#(", f"{network}#("),
        parameters,
        file_filter,
    )


def write_rom_skeleton(
    build_dir: Path,
    rom: str,
    *,
    size: int,
    bitwidth: int,
    file_filter: Callable[[Path], bool] = lambda file: True,
) -> Path:
    """Writes the Verilog skeleton for reading a generated ROM (lutrom_single_port) into its folder.

    It has the interface of the test environment of elasticAI.hw_measurements (test_dut.v). Call it
    after the ROM is generated, because its hash is written into the skeleton (SKELETON_ID).

    :param build_dir: Folder with the Verilog file of the ROM
    :param rom: Name of the module of the ROM, which delivers one value per address
    :param size: Number of stored values
    :param bitwidth: Bitwidth of each value
    :param file_filter: Returns False for the files of `build_dir` which are not part of the ROM
    :return: Path of the skeleton
    """
    parameters = {"BITWIDTH_OUT": bitwidth, "SIZE_OUTPUT": size}
    return _write_skeleton(
        SKELETON_ROM_FILE,
        build_dir,
        ("ROM_TOP ROM", f"{rom} ROM"),
        parameters,
        file_filter,
    )


def _write_skeleton(
    name: str,
    build_dir: Path,
    module: tuple[str, str],
    parameters: dict[str, int],
    file_filter: Callable[[Path], bool],
) -> Path:
    text = (files("elasticai.creator_plugins.skeleton") / "verilog" / name).read_text()
    for parameter, value in parameters.items():
        text = re.sub(rf"(parameter integer {parameter} = )\d+", rf"\g<1>{value}", text)
    skeleton = Path(build_dir) / name
    skeleton.write_text(text.replace(*module))

    updater = VerilogHwFunctionIdUpdater(Path(build_dir), skeleton, file_filter)
    updater.compute_id()
    updater.write_id()
    return skeleton
