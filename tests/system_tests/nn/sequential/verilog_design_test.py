import re
from pathlib import Path

import pytest
import torch

from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.nn.fixed_point import (
    ArgMax,
    Conv1d,
    DepthwiseSeparableConv1d,
    Flatten1d,
    Linear,
    MaxPooling1d,
    PointwiseConv1d,
    ReLU,
)
from elasticai.creator.nn.sequential.design import Sequential as SequentialDesign
from elasticai.creator.nn.sequential.layer import Sequential
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.design.ports import Port

EXPECTED_TOP_MODULE = """module NET#(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer SIZE_INPUT = 6,
    parameter integer SIZE_OUTPUT = 2,
    parameter integer NUM_READ_OUT = 1,
    parameter integer NUM_READ_IN = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    output wire [NUM_READ_IN*$clog2(SIZE_INPUT + 1)-1:0] ADR_IN,
    input wire signed [NUM_READ_IN* BITWIDTH_IN-1:0] DATA_IN,
    input wire [NUM_READ_OUT*$clog2(SIZE_OUTPUT + 1)-1:0] ADR_OUT,
    output wire signed [NUM_READ_OUT* BITWIDTH_OUT-1:0] DATA_OUT,
    output wire DATA_VALID
);"""


class LayerWithoutVerilogExport(Design):
    @property
    def port(self) -> Port:
        return create_port(x_width=8, y_width=8)

    def save_to(self, destination: SavablePath) -> None:  # type: ignore
        pass


def create_linear(in_features: int, out_features: int) -> Linear:
    return Linear(
        in_features=in_features,
        out_features=out_features,
        total_bits=8,
        frac_bits=4,
    )


def create_conv1d(in_channels: int, out_channels: int, signal_length: int) -> Conv1d:
    layer = Conv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=3,
        total_bits=8,
        frac_bits=4,
    )
    layer(torch.zeros(1, in_channels, signal_length))
    return layer


def port_declarations(verilog_code: str) -> list[tuple[str, ...]]:
    """Returns direction, sign, range and name of each port, ignoring wire/reg."""
    pattern = r"^\s*(input|output)\s+(?:wire|reg)\s+(signed\s+)?(\[[^\]]+\]\s+)?(\w+)"
    return re.findall(pattern, verilog_code, flags=re.MULTILINE)


@pytest.fixture
def build_dir(tmp_path: Path) -> Path:
    destination = tmp_path / "build" / "net"
    model = Sequential(create_linear(6, 4), ReLU(total_bits=8), create_linear(4, 2))
    model.create_design("net").save_to(destination, take_vhdl=False)
    return destination


class TestSequentialVerilogExport:
    def test_top_module_provides_interface_with_network_sizes(
        self, build_dir: Path
    ) -> None:
        actual = (build_dir / "net.v").read_text()
        header = EXPECTED_TOP_MODULE.splitlines()
        lines = actual.splitlines()
        start = lines.index(header[0])
        assert lines[start : start + len(header)] == header
        assert actual.rstrip().endswith("endmodule")

    def test_top_module_has_a_header_with_the_name_of_the_network(
        self, build_dir: Path
    ) -> None:
        lines = (build_dir / "net.v").read_text().splitlines()
        assert lines[0].startswith("//////")
        assert any(
            line.startswith("// Module Name:") and "network NET" in line
            for line in lines
        )
        for field in ("Create Date:", "Processing:", "Parameters:", "Ports:"):
            assert any(line.startswith(f"// {field}") for line in lines), field
        assert not any("$" in line.replace("$clog2", "") for line in lines)

    def test_layers_are_connected_in_their_order(self, build_dir: Path) -> None:
        top = (build_dir / "net.v").read_text()
        assert re.search(r"^    LINEAR_ARRAY\w* #\($", top, re.MULTILINE)
        assert re.search(r"^    \) i_linear_0 \($", top, re.MULTILINE)
        assert re.search(
            r"^        \.NUM_INPUTS\(NUM_MULT_I_LINEAR_1\)$", top, re.MULTILINE
        )
        assert "        .NUM_RD(NUM_MULT_I_LINEAR_1)" in top.splitlines()
        assert re.search(r"^    \) i_relu_0 \($", top, re.MULTILINE)
        assert re.search(r"^    \) i_linear_1 \($", top, re.MULTILINE)
        for connection in (
            "        .ADR_IN(ADR_IN),",
            "        .DATA_IN(DATA_IN),",
            "        .ADR_OUT(i_linear_1_ADR_IN),",
            "        .NUM_RD(NUM_READ_OUT)",
            "        .DO_CALC(DO_CALC),",
            "        .MOD_RDY(MOD_RDY),",
            "        .NEXT_RDY(i_linear_1_MOD_RDY),",
            "        .DATA_OUT(i_linear_0_DATA_OUT),",
            "        .A(i_linear_0_DATA_OUT),",
            "        .Q(i_relu_0_Q)",
            "        .DATA_IN(i_relu_0_Q),",
            "        .ADR_OUT(ADR_OUT),",
            "        .DO_CALC(i_linear_0_DATA_VALID),",
            "        .NEXT_RDY(NEXT_RDY),",
            "        .DATA_OUT(DATA_OUT),",
            "        .DATA_VALID(DATA_VALID)",
        ):
            assert connection in top.splitlines(), connection

    def test_signals_are_declared_once_and_nothing_is_assigned(
        self, build_dir: Path
    ) -> None:
        top = (build_dir / "net.v").read_text()
        wires = re.findall(r"^    wire (?:\[\d+:0\] )?(\w+);$", top, re.MULTILINE)
        assert sorted(wires) == [
            "i_linear_0_DATA_OUT",
            "i_linear_0_DATA_VALID",
            "i_linear_1_ADR_IN",
            "i_linear_1_MOD_RDY",
            "i_relu_0_Q",
        ]
        assert not re.findall(r"^\s*assign (\w+)", top, re.MULTILINE)
        assert "genvar" not in top

    def test_parameters_of_the_layers_are_set_in_the_instances(
        self, build_dir: Path
    ) -> None:
        top = (build_dir / "net.v").read_text()
        assert re.findall(r"^        \.NUM_MULT\((\w+)\),$", top, re.MULTILINE) == [
            "NUM_READ_IN",
            "NUM_MULT_I_LINEAR_1",
        ]
        assert re.findall(
            r"^    localparam integer (NUM_MULT_\w+) = \d+;$", top, re.MULTILINE
        ) == ["NUM_MULT_I_LINEAR_1"]

    def test_each_layer_is_written_into_its_own_subfolder(
        self, build_dir: Path
    ) -> None:
        for file in (
            "linear_0/linear_array_linear_0.v",
            "linear_0/lutrom_single_port_linear_0_weights.v",
            "linear_0/lutrom_single_port_linear_0_bias.v",
            "shared/mac_core.v",
            "shared/mult_dsp_signed.v",
            "relu_0/relu_relu_0.v",
            "linear_1/linear_array_linear_1.v",
        ):
            assert (build_dir / file).is_file(), file

    @pytest.mark.parametrize(
        "model",
        [
            Sequential(create_linear(6, 4), ReLU(total_bits=8), create_linear(4, 2)),
            Sequential(Sequential(create_linear(6, 4)), create_linear(4, 2)),
            Sequential(
                create_conv1d(2, 3, 8), create_conv1d(3, 2, 6), create_linear(8, 2)
            ),
        ],
        ids=["flat", "nested", "convolution"],
    )
    def test_each_module_is_defined_only_once(
        self, tmp_path: Path, model: Sequential
    ) -> None:
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        modules = [
            name
            for file in tmp_path.rglob("*.v")
            for name in re.findall(
                r"^\s*module\s+(\w+)", file.read_text(), flags=re.MULTILINE
            )
        ]
        assert sorted(modules) == sorted(set(modules))

    def test_top_module_has_the_same_ports_as_linear_array(
        self, build_dir: Path
    ) -> None:
        top_code = (build_dir / "net.v").read_text()
        top = port_declarations(
            re.sub(r"BITWIDTH_(IN|OUT)\b", "BITWIDTH", top_code).replace(
                "NUM_READ_OUT", "NUM_RD"
            )
        )
        linear_array = port_declarations(
            (build_dir / "linear_0" / "linear_array_linear_0.v").read_text()
        )
        assert len(top) == 11
        assert [port[-1] for port in top] == [
            "CLK_SYS",
            "RSTN",
            "EN",
            "DO_CALC",
            "MOD_RDY",
            "NEXT_RDY",
            "ADR_IN",
            "DATA_IN",
            "ADR_OUT",
            "DATA_OUT",
            "DATA_VALID",
        ]
        assert {port[-1] for port in linear_array} >= {"ADR_IN", "DATA_IN"}
        not_compared = {"ADR_IN", "DATA_IN", "DATA_OUT"}
        assert [port for port in top if port[-1] not in not_compared] == [
            port for port in linear_array if port[-1] not in not_compared
        ]
        assert [port[:2] for port in top if port[-1] == "DATA_OUT"] == [
            port[:2] for port in linear_array if port[-1] == "DATA_OUT"
        ]

    def test_sizes_are_taken_from_nested_sequential(self, tmp_path: Path) -> None:
        model = Sequential(Sequential(create_linear(6, 4)), create_linear(4, 2))
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        top = (tmp_path / "net.v").read_text()
        assert "parameter integer SIZE_INPUT = 6," in top
        assert "parameter integer SIZE_OUTPUT = 2,\n" in top
        assert (tmp_path / "sequential_0" / "sequential_0.v").is_file()

    def test_sizes_are_taken_from_convolution_layers(self, tmp_path: Path) -> None:
        model = Sequential(create_conv1d(2, 3, 8), create_conv1d(3, 2, 6))
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        top = (tmp_path / "net.v").read_text()
        assert "parameter integer SIZE_INPUT = 16," in top
        assert "parameter integer SIZE_OUTPUT = 8,\n" in top

    def test_sizes_are_taken_from_grouped_convolution_layers(
        self, tmp_path: Path
    ) -> None:
        layer = Conv1d(
            in_channels=4,
            out_channels=6,
            kernel_size=3,
            total_bits=8,
            frac_bits=4,
            groups=2,
        )
        model = Sequential(layer)
        model(torch.zeros(1, 4, 8))
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        top = (tmp_path / "net.v").read_text()
        assert "parameter integer SIZE_INPUT = 32," in top
        assert "parameter integer SIZE_OUTPUT = 36,\n" in top
        assert (tmp_path / "conv1d_0" / "grouped_conv1d_array_conv1d_0.v").is_file()

    def test_sizes_are_taken_from_separable_and_pointwise_layers(
        self, tmp_path: Path
    ) -> None:
        model = Sequential(
            DepthwiseSeparableConv1d(
                total_bits=8,
                frac_bits=4,
                in_channels=2,
                out_channels=3,
                kernel_size=3,
            ),
            PointwiseConv1d(total_bits=8, frac_bits=4, in_channels=3, out_channels=4),
        )
        model(torch.zeros(1, 2, 8))
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        top = (tmp_path / "net.v").read_text()
        assert "parameter integer SIZE_INPUT = 16," in top
        assert "parameter integer SIZE_OUTPUT = 24,\n" in top
        assert (
            tmp_path
            / "depthwiseseparableconv1d_0"
            / "dwsep_conv1d_array_depthwiseseparableconv1d_0.v"
        ).is_file()
        assert (
            tmp_path
            / "pointwiseconv1d_0"
            / "pointwise_conv1d_array_pointwiseconv1d_0.v"
        ).is_file()

    def test_sizes_are_taken_from_pooling_layers(self, tmp_path: Path) -> None:
        model = Sequential(
            create_conv1d(2, 3, 8),
            MaxPooling1d(total_bits=8, kernel_size=2),
            Flatten1d(total_bits=8),
        )
        model(torch.zeros(1, 2, 8))
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        top = (tmp_path / "net.v").read_text()
        assert "parameter integer SIZE_INPUT = 16," in top
        assert "parameter integer SIZE_OUTPUT = 9,\n" in top

    def test_output_has_the_bitwidth_of_the_argmax_index(self, tmp_path: Path) -> None:
        model = Sequential(create_linear(6, 4), ArgMax(total_bits=8))
        model(torch.zeros(1, 6))
        model.create_design("net").save_to(tmp_path, take_vhdl=False)
        top = (tmp_path / "net.v").read_text()
        assert "parameter integer BITWIDTH_IN = 8," in top
        assert "parameter integer BITWIDTH_OUT = 2," in top
        assert "parameter integer SIZE_INPUT = 6," in top
        assert "parameter integer SIZE_OUTPUT = 1,\n" in top
        assert (tmp_path / "argmax_0" / "argmax_argmax_0.v").is_file()

    def test_fails_without_linear_layer(self, tmp_path: Path) -> None:
        design = Sequential(ReLU(total_bits=8)).create_design("net")
        with pytest.raises(NotImplementedError, match="convolution or pooling layer"):
            design.save_to(tmp_path, take_vhdl=False)

    def test_fails_for_layer_without_verilog_export(self, tmp_path: Path) -> None:
        design = SequentialDesign([LayerWithoutVerilogExport("dummy_0")], name="net")
        with pytest.raises(NotImplementedError, match="has no Verilog export"):
            design.save_to(tmp_path, take_vhdl=False)

    def test_needs_a_pathlib_path(self, tmp_path: Path) -> None:
        design = Sequential(create_linear(6, 2)).create_design("net")
        with pytest.raises(TypeError, match="pathlib.Path"):
            design.save_to(
                OnDiskPath("net", parent=tmp_path.as_posix()), take_vhdl=False
            )
