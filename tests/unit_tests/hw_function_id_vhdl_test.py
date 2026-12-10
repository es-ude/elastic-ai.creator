from pathlib import Path

from elasticai.creator.hw_function_id import HwFunctionIdUpdater, normalize_vhdl

CODE = """library ieee;
use ieee.std_logic_1164.all;

entity a is
  port (clk : in std_logic; q : out std_logic);
end entity;

architecture rtl of a is
  constant TEXT : string := "a -- b /* c */";
begin
  q <= '1' when clk = '"' else '0';
end architecture;
"""


def replace_id(code, _id):
    return iter(code)


def compute_id(folder: Path) -> bytes:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "skeleton_pkg.vhd"
    if not target.exists():
        target.write_text("-- target\n")
    updater = HwFunctionIdUpdater(folder, target, replace_id)
    updater.compute_id()
    return updater.id


def test_comments_are_removed_but_not_in_strings_and_characters() -> None:
    result = normalize_vhdl(CODE)
    assert "a -- b /* c */" in result
    assert "'\"'" in result
    assert "q <= '1' when" in result
    assert normalize_vhdl("a <= b; -- comment\nc <= d; /* block\n */ e;") == (
        "a <= b; c <= d; e;"
    )


def test_doubled_quotes_stay_in_the_string() -> None:
    assert normalize_vhdl('x := "a""--b"; -- c') == 'x := "a""--b";'


def test_id_does_not_change_with_comments_and_white_space(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    other = tmp_path / "other"
    plain.mkdir()
    other.mkdir()
    (plain / "a.vhd").write_text(CODE)
    commented = "-- header\n" + CODE.replace(
        "entity a is", "entity a is -- the entity"
    ).replace("begin", "begin\n  /* block */").replace("  ", "    ")
    (other / "a.vhd").write_text(commented)
    assert compute_id(plain) == compute_id(other)


def test_id_changes_with_the_code_and_with_other_files(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    third = tmp_path / "third"
    for folder, text in (
        (first, CODE),
        (second, CODE.replace("'0'", "'1'")),
        (third, CODE),
    ):
        folder.mkdir()
        (folder / "a.vhd").write_text(text)
    (third / "data.txt").write_text("-- not a comment")
    assert compute_id(first) != compute_id(second)
    assert compute_id(first) != compute_id(third)
    (third / "data.txt").write_text("-- not a comment!")
    changed = compute_id(third)
    (third / "data.txt").write_text("-- not a comment")
    assert changed != compute_id(third)
