from pathlib import Path

import pytest
import torch

from elasticai.creator.nn.fixed_point import (
    AvgPooling1d,
    Conv1d,
    Flatten1d,
    Linear,
    MaxPooling1d,
    ReLU,
)
from elasticai.creator.nn.sequential.layer import Sequential

TOTAL_BITS = 8
FRAC_BITS = 4


def conv1d(in_channels: int, out_channels: int, kernel_size: int) -> Conv1d:
    return Conv1d(
        total_bits=TOTAL_BITS,
        frac_bits=FRAC_BITS,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
    )


def build_model(pooling: torch.nn.Module) -> Sequential:
    model = Sequential(
        conv1d(1, 3, 3),
        pooling,
        ReLU(total_bits=TOTAL_BITS),
        Flatten1d(total_bits=TOTAL_BITS),
        Linear(
            total_bits=TOTAL_BITS, frac_bits=FRAC_BITS, in_features=21, out_features=2
        ),
    )
    model(torch.zeros(1, 1, 16))
    return model


def save(model: Sequential, destination: Path, **options: object) -> str:
    model.create_design("net").save_to(destination, take_vhdl=False, **options)
    return (destination / "net.v").read_text()


def pooling_layers() -> list[tuple[str, torch.nn.Module]]:
    return [
        ("max", MaxPooling1d(total_bits=TOTAL_BITS, kernel_size=2)),
        (
            "avg",
            AvgPooling1d(total_bits=TOTAL_BITS, frac_bits=FRAC_BITS, kernel_size=2),
        ),
    ]


class TestFusePooling:
    @pytest.mark.parametrize("kind", ["max", "avg"])
    def test_pooling_after_a_convolution_is_no_module_of_its_own(
        self, tmp_path: Path, kind: str
    ) -> None:
        pooling = dict(pooling_layers())[kind]
        top = save(build_model(pooling), tmp_path / "net")

        assert "i_conv1d_0" in top
        assert "i_maxpooling1d_0" not in top
        assert "i_avgpooling1d_0" not in top
        assert not (tmp_path / "net" / "maxpooling1d_0").exists()
        assert not (tmp_path / "net" / "avgpooling1d_0").exists()

    @pytest.mark.parametrize(
        "kind, mode", [("max", "POOL_MODE = 1"), ("avg", "POOL_MODE = 2")]
    )
    def test_the_convolution_gets_mode_and_size(
        self, tmp_path: Path, kind: str, mode: str
    ) -> None:
        model = build_model(dict(pooling_layers())[kind])
        save(model, tmp_path / "net")

        code = (tmp_path / "net" / "conv1d_0" / "conv1d_array_conv1d_0.v").read_text()
        assert f"parameter integer {mode}" in code
        assert "parameter integer POOL_SIZE = 2" in code

    def test_the_sizes_of_the_network_do_not_change(self, tmp_path: Path) -> None:
        top = save(build_model(pooling_layers()[0][1]), tmp_path / "net")

        assert "parameter integer SIZE_INPUT = 16" in top
        assert "parameter integer SIZE_OUTPUT = 2" in top

    def test_exporting_can_be_repeated(self, tmp_path: Path) -> None:
        design = build_model(pooling_layers()[0][1]).create_design("net")

        design.save_to(tmp_path / "a", take_vhdl=False)
        design.save_to(tmp_path / "b", take_vhdl=False)

        for name in ("a", "b"):
            assert "i_maxpooling1d_0" not in (tmp_path / name / "net.v").read_text()
            code = (
                tmp_path / name / "conv1d_0" / "conv1d_array_conv1d_0.v"
            ).read_text()
            assert "parameter integer POOL_MODE = 1" in code

    @pytest.mark.parametrize(
        "kernel, stride, windows", [(4, 2, 6), (2, 3, 5), (3, 1, 12)]
    )
    def test_windows_with_any_stride_are_fused(
        self, tmp_path: Path, kernel: int, stride: int, windows: int
    ) -> None:
        pooling = MaxPooling1d(total_bits=TOTAL_BITS, kernel_size=kernel, stride=stride)
        model = Sequential(
            conv1d(1, 3, 3),
            pooling,
            Flatten1d(total_bits=TOTAL_BITS),
            Linear(
                total_bits=TOTAL_BITS,
                frac_bits=FRAC_BITS,
                in_features=3 * windows,
                out_features=2,
            ),
        )
        model(torch.zeros(1, 1, 16))

        top = save(model, tmp_path / "net")

        code = (tmp_path / "net" / "conv1d_0" / "conv1d_array_conv1d_0.v").read_text()
        assert f"parameter integer POOL_SIZE = {kernel}" in code
        assert f"parameter integer POOL_STEP = {stride}" in code
        assert "i_maxpooling1d_0" not in top

    @pytest.mark.parametrize("kind", ["max", "avg"])
    def test_pooling_can_be_a_module_of_its_own(
        self, tmp_path: Path, kind: str
    ) -> None:
        model = build_model(dict(pooling_layers())[kind])

        top = save(model, tmp_path / "net", fuse_pooling=False)

        assert f"i_{kind}pooling1d_0" in top
        assert (tmp_path / "net" / f"{kind}pooling1d_0").is_dir()
        code = (tmp_path / "net" / "conv1d_0" / "conv1d_array_conv1d_0.v").read_text()
        assert "parameter integer POOL_MODE = 0" in code
        assert "parameter integer SIZE_INPUT = 16" in top
        assert "parameter integer SIZE_OUTPUT = 2" in top

    def test_pooling_after_other_layers_is_a_module_of_its_own(
        self, tmp_path: Path
    ) -> None:
        model = Sequential(
            conv1d(1, 3, 3),
            ReLU(total_bits=TOTAL_BITS),
            MaxPooling1d(total_bits=TOTAL_BITS, kernel_size=2),
            Flatten1d(total_bits=TOTAL_BITS),
        )
        model(torch.zeros(1, 1, 16))

        top = save(model, tmp_path / "net")

        assert "i_maxpooling1d_0" in top
        code = (tmp_path / "net" / "conv1d_0" / "conv1d_array_conv1d_0.v").read_text()
        assert "parameter integer POOL_MODE = 0" in code

    def test_fused_convolution_has_the_size_of_the_pooling(self) -> None:
        model = build_model(pooling_layers()[0][1])
        design = model.create_design("net")
        conv_design = design._subdesigns[0]  # type: ignore[attr-defined]

        assert conv_design.out_feature_num == 3 * 14
        conv_design.fuse_pooling(1, 2)
        assert conv_design.out_feature_num == 3 * 7
        conv_design.fuse_pooling(1, 4, 2)
        assert conv_design.out_feature_num == 3 * 6
        conv_design.fuse_pooling(0, 1)
        assert conv_design.out_feature_num == 3 * 14

    @pytest.mark.parametrize(
        "mode, size, stride", [(3, 2, 2), (1, 0, 1), (1, 15, 1), (2, 3, 3), (1, 2, 0)]
    )
    def test_design_rejects_unsupported_pooling(
        self, mode: int, size: int, stride: int
    ) -> None:
        conv_design = (
            build_model(pooling_layers()[0][1]).create_design("net")._subdesigns[0]
        )  # type: ignore[attr-defined]

        with pytest.raises(ValueError):
            conv_design.fuse_pooling(mode, size, stride)
