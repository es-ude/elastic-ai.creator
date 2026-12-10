import hashlib
import os
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from elasticai.creator.hw_function_id import HwFunctionIdUpdater as _generalUpdater


class HwFunctionIdUpdater:
    def __init__(
        self,
        build_dir: Path,
    ):
        target_file_name = "skeleton_pkg.vhd"
        target_file = None
        for top, dirs, files in os.walk(build_dir):
            if target_file_name in files:
                target_file = Path(top) / target_file_name
        if target_file is None:
            raise FileNotFoundError(
                f"target file {target_file_name} not found in build dir {build_dir}"
            )
        self._updater = _generalUpdater(build_dir, target_file, _replace_id_in_vhdl)

    def compute_id(self) -> None:
        self._updater.compute_id()

    def write_id(self) -> None:
        self._updater.write_id()

    @property
    def id(self) -> bytes:
        return self._updater.id


def _replace_id_in_vhdl(code: Iterable[str], id: bytes) -> Iterator[str]:
    def split_hex(hex: str):
        for i in range(0, len(hex), 2):
            yield hex[i : i + 2]

    def _is_id(line: str):
        return line.strip().startswith("constant SKELETON_ID")

    def _build_skeleton_id_line(id: Iterable[str]) -> str:
        id_str = ", ".join(f'x"{b.upper()}"' for b in id)

        return f"  constant SKELETON_ID : skeleton_id_t := ({id_str});"

    digest_as_hex_array = tuple(split_hex(id.hex()))

    for line in code:
        if _is_id(line):
            yield _build_skeleton_id_line(digest_as_hex_array)
            yield "\n"
        else:
            yield line


VERILOG_SUFFIXES = (".v", ".sv")
VERILOG_HASH_LINE = re.compile(
    r"^(\s*localparam\s+\[63:0\]\s+NETWORK_HASH\s*=\s*)[^;]*;"
)


def calculate_verilog_hash(
    folder: Path, file_filter: Callable[[Path], bool] = lambda file: True
) -> int:
    """64-bit hash of all Verilog files of a folder, without comments.

    The files of the folder and of its subfolders are read in the order of their relative
    paths. Comments are removed and runs of white space are reduced to one space, text in
    double quotes stays as it is. The hash depends on the code and on the relative paths of
    the files, not on the place of the folder.

    :param folder: Folder with the Verilog files (.v and .sv), e.g. of a top module
    :param file_filter: Returns False for the files which are not part of the hash
    :return: Hash as unsigned integer of 64 bit
    """
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    files = sorted(
        (
            file
            for file in root.rglob("*")
            if file.suffix in VERILOG_SUFFIXES and file.is_file() and file_filter(file)
        ),
        key=lambda file: file.relative_to(root).as_posix(),
    )
    if not files:
        raise ValueError(f"{root} has no Verilog file")
    digest = hashlib.blake2b(digest_size=8)
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(_normalize(file.read_text()).encode())
        digest.update(b"\0")
    return int.from_bytes(digest.digest(), "big")


def _normalize(text: str) -> str:
    out: list[str] = []
    i, size = 0, len(text)
    while i < size:
        char, pair = text[i], text[i : i + 2]
        if char == '"':
            end = i + 1
            while end < size and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            out.append(text[i : end + 1])
            i = end + 1
        elif pair == "//":
            end = text.find("\n", i)
            i = size if end < 0 else end
        elif pair == "/*":
            end = text.find("*/", i + 2)
            i = size if end < 0 else end + 2
            _add_space(out)
        elif char.isspace():
            _add_space(out)
            i += 1
        else:
            out.append(char)
            i += 1
    return "".join(out).strip()


def _add_space(out: list[str]) -> None:
    if out and out[-1] != " ":
        out.append(" ")


class VerilogHwFunctionIdUpdater:
    """Hash of the Verilog files of a network, written into the Verilog skeleton.

    The hash is calculated with calculate_verilog_hash over the files in `build_dir`, the
    skeleton file itself is not part of it. write_id replaces the line
    `localparam [63:0] NETWORK_HASH = ...;` of the skeleton (skeleton_network.v), the
    skeleton makes the value readable in its registers HASH_0 to HASH_7.

    ```python
    updater = VerilogHwFunctionIdUpdater(build_dir, build_dir / "skeleton_network.v")
    updater.compute_id()
    updater.write_id()
    print(updater.id.hex())
    ```
    """

    def __init__(
        self,
        build_dir: Path,
        skeleton_file: Path,
        file_filter: Callable[[Path], bool] = lambda file: True,
    ):
        """
        :param build_dir: Folder with the generated Verilog files of the network
        :param skeleton_file: Verilog skeleton with the line of NETWORK_HASH
        :param file_filter: Returns False for the files of `build_dir` which are not part of the
            network (e.g. other files of the board design)
        """
        self._build_dir = Path(build_dir)
        self._skeleton_file = Path(skeleton_file)
        self._file_filter = file_filter
        self._id = bytes(8)

    def _is_part_of_network(self, file: Path) -> bool:
        return not file.samefile(self._skeleton_file) and self._file_filter(file)

    def compute_id(self) -> None:
        value = calculate_verilog_hash(self._build_dir, self._is_part_of_network)
        self._id = value.to_bytes(8, "big")

    def write_id(self) -> None:
        lines = self._skeleton_file.read_text().splitlines(keepends=True)
        replaced = False
        for index, line in enumerate(lines):
            match = VERILOG_HASH_LINE.match(line)
            if match is not None:
                lines[index] = f"{match.group(1)}64'h{self._id.hex().upper()};\n"
                replaced = True
        if not replaced:
            raise ValueError(
                f"{self._skeleton_file} has no line 'localparam [63:0] NETWORK_HASH = ...;'"
            )
        self._skeleton_file.write_text("".join(lines))

    @property
    def id(self) -> bytes:
        return self._id
