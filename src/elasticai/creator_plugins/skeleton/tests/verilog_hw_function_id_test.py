from importlib.resources import files
from pathlib import Path

import pytest

from elasticai.creator_plugins import skeleton
from elasticai.creator_plugins.skeleton.hw_function_id import (
    VerilogHwFunctionIdUpdater,
    calculate_verilog_hash,
)

MODULE = """module A#(
    parameter integer WIDTH = 8
)(
    input wire CLK,
    output wire [WIDTH-1:0] Q
);
    assign Q = {WIDTH{1'b0}};
endmodule
"""

SKELETON = (
    "module SKELETON_NETWORK;\n"
    "    localparam [63:0] NETWORK_HASH = 64'h0000000000000000;\n"
    "endmodule\n"
)


def write(folder: Path, name_to_text: dict[str, str]) -> Path:
    for name, text in name_to_text.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return folder


def test_hash_is_an_unsigned_64_bit_number(tmp_path: Path) -> None:
    value = calculate_verilog_hash(write(tmp_path, {"a.v": MODULE}))
    assert isinstance(value, int)
    assert 0 <= value < 2**64


def test_hash_is_the_same_for_the_same_files_in_another_folder(tmp_path: Path) -> None:
    first = write(tmp_path / "first", {"a.v": MODULE})
    second = write(tmp_path / "second", {"a.v": MODULE})
    assert calculate_verilog_hash(first) == calculate_verilog_hash(second)


def test_line_and_block_comments_do_not_change_the_hash(tmp_path: Path) -> None:
    commented = (
        "// Copied on: 12/06/2026, 11:24:00\n"
        "/* header\n   over several lines */\n"
        + MODULE.replace("endmodule", "// end\nendmodule /* done */")
        .replace("input wire CLK,", "input wire CLK, // clock")
        .replace("assign", "/* drive */ assign")
    )
    plain = write(tmp_path / "plain", {"a.v": MODULE})
    other = write(tmp_path / "other", {"a.v": commented})
    assert calculate_verilog_hash(plain) == calculate_verilog_hash(other)


def test_white_space_does_not_change_the_hash(tmp_path: Path) -> None:
    spaced = MODULE.replace("    ", "\t\t").replace("\n", "\n\n").replace(" ", "   ")
    plain = write(tmp_path / "plain", {"a.v": MODULE})
    other = write(tmp_path / "other", {"a.v": spaced})
    assert calculate_verilog_hash(plain) == calculate_verilog_hash(other)


def test_changed_code_changes_the_hash(tmp_path: Path) -> None:
    plain = write(tmp_path / "plain", {"a.v": MODULE})
    other = write(tmp_path / "other", {"a.v": MODULE.replace("= 8", "= 9")})
    assert calculate_verilog_hash(plain) != calculate_verilog_hash(other)


def test_comment_signs_in_a_string_are_code(tmp_path: Path) -> None:
    first = write(tmp_path / "first", {"a.v": 'initial $display("a // b");\n'})
    second = write(tmp_path / "second", {"a.v": 'initial $display("a // c");\n'})
    assert calculate_verilog_hash(first) != calculate_verilog_hash(second)


def test_other_files_and_the_place_of_the_files_matter(tmp_path: Path) -> None:
    one = write(tmp_path / "one", {"a.v": MODULE})
    two = write(tmp_path / "two", {"a.v": MODULE, "sub/b.sv": MODULE})
    moved = write(tmp_path / "moved", {"sub/a.v": MODULE})
    assert calculate_verilog_hash(one) != calculate_verilog_hash(two)
    assert calculate_verilog_hash(one) != calculate_verilog_hash(moved)
    write(tmp_path / "one", {"readme.txt": "text", "a.vhd": "entity x is end;"})
    assert calculate_verilog_hash(one) == calculate_verilog_hash(
        write(tmp_path / "same", {"a.v": MODULE})
    )


def test_folder_without_verilog_files_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        calculate_verilog_hash(write(tmp_path / "empty", {"a.txt": "x"}))
    with pytest.raises(FileNotFoundError):
        calculate_verilog_hash(tmp_path / "missing")


def test_updater_writes_the_hash_of_the_network_into_the_skeleton(
    tmp_path: Path,
) -> None:
    network = write(tmp_path / "network", {"a.v": MODULE})
    skeleton_file = (
        write(network, {"skeleton_network.v": SKELETON}) / "skeleton_network.v"
    )
    updater = VerilogHwFunctionIdUpdater(network, skeleton_file)
    updater.compute_id()
    updater.write_id()
    expected = calculate_verilog_hash(
        network, lambda file: file.name != "skeleton_network.v"
    )
    assert updater.id == expected.to_bytes(8, "big")
    assert f"localparam [63:0] NETWORK_HASH = 64'h{expected:016X};" in (
        skeleton_file.read_text()
    )
    assert skeleton_file.read_text().count("NETWORK_HASH") == 1
    first = updater.id
    updater.compute_id()
    assert updater.id == first


def test_hash_does_not_depend_on_the_skeleton_and_other_filtered_files(
    tmp_path: Path,
) -> None:
    network = write(
        tmp_path / "network", {"a.v": MODULE, "board.v": "module B; endmodule"}
    )
    skeleton_file = (
        write(network, {"skeleton_network.v": SKELETON}) / "skeleton_network.v"
    )
    updater = VerilogHwFunctionIdUpdater(
        network, skeleton_file, lambda file: file.name != "board.v"
    )
    updater.compute_id()
    updater.write_id()
    updater.compute_id()
    only_network = write(tmp_path / "only", {"a.v": MODULE})
    assert updater.id == calculate_verilog_hash(only_network).to_bytes(8, "big")


def test_updater_needs_the_line_of_the_hash(tmp_path: Path) -> None:
    network = write(
        tmp_path / "network",
        {"a.v": MODULE, "skeleton_network.v": "module S; endmodule\n"},
    )
    updater = VerilogHwFunctionIdUpdater(network, network / "skeleton_network.v")
    updater.compute_id()
    with pytest.raises(ValueError):
        updater.write_id()


def test_skeleton_of_the_plugin_has_the_line_of_the_hash() -> None:
    text = (Path(str(files(skeleton))) / "verilog" / "skeleton_network.v").read_text()
    lines = [
        line for line in text.splitlines() if "localparam [63:0] NETWORK_HASH" in line
    ]
    assert lines == ["    localparam [63:0] NETWORK_HASH = 64'h0000000000000000;"]
