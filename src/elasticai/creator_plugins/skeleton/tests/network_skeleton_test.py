from pathlib import Path

from elasticai.creator_plugins.skeleton.hw_function_id import calculate_verilog_hash
from elasticai.creator_plugins.skeleton.network_skeleton import (
    SKELETON_FILE,
    SKELETON_ROM_FILE,
    write_network_skeleton,
    write_rom_skeleton,
)


def test_skeleton_gets_the_network_its_sizes_and_the_hash(tmp_path: Path) -> None:
    (tmp_path / "my_network.v").write_text("module MY_NETWORK; endmodule\n")
    (tmp_path / "board.v").write_text("module BOARD; endmodule\n")

    def is_network(file: Path) -> bool:
        return file.name == "my_network.v"

    file = write_network_skeleton(
        tmp_path,
        "MY_NETWORK",
        size_input=22,
        size_output=3,
        bitwidth_in=12,
        bitwidth_out=10,
        num_read_in=4,
        out_signed=False,
        file_filter=is_network,
    )

    text = file.read_text()
    assert file == tmp_path / SKELETON_FILE
    assert "    MY_NETWORK#(" in text
    assert "NETWORK_TOP#(" not in text
    for line in (
        "parameter integer SIZE_INPUT = 22,",
        "parameter integer SIZE_OUTPUT = 3,",
        "parameter integer BITWIDTH_IN = 12,",
        "parameter integer BITWIDTH_OUT = 10,",
        "parameter integer NUM_READ_IN = 4,",
        "parameter integer OUT_SIGNED = 0,",
    ):
        assert line in text
    expected = calculate_verilog_hash(tmp_path, is_network)
    assert f"localparam [63:0] SKELETON_ID = 64'h{expected:016X};" in text


def test_rom_skeleton_gets_the_rom_its_size_and_the_hash(tmp_path: Path) -> None:
    (tmp_path / "my_rom.v").write_text("module MY_ROM; endmodule\n")

    file = write_rom_skeleton(tmp_path, "MY_ROM", size=23, bitwidth=12)

    text = file.read_text()
    assert file == tmp_path / SKELETON_ROM_FILE
    assert "    MY_ROM ROM (" in text
    assert "ROM_TOP" not in text
    assert "parameter integer SIZE_OUTPUT = 23," in text
    assert "parameter integer BITWIDTH_OUT = 12," in text
    expected = calculate_verilog_hash(tmp_path, lambda file: file.name == "my_rom.v")
    assert f"localparam [63:0] SKELETON_ID = 64'h{expected:016X};" in text
