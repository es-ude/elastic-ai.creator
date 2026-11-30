import pytest
import torch

from elasticai.creator.nn.fixed_point.linear import Linear
from elasticai.creator_plugins.linear.utils import build_parameter_memory


def test_design_export_estimates_bits_oversize(tmp_path) -> None:
    layer = Linear(in_features=6, out_features=2, total_bits=8, frac_bits=4)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[1] = 127 / 16
        layer.bias.zero_()

    layer.create_design("net").save_to(tmp_path, take_vhdl=False)

    code = (tmp_path / "linear_array_net.v").read_text()
    # 18 bits are enough for 6 * 127 * 128, the worst case would use 3 extra bits
    assert "localparam integer BITS_OVERSIZE = 2;\n" in code


@pytest.mark.parametrize("num_mult", [1, 2])
def test_export_with_bram_flag(tmp_path, num_mult: int) -> None:
    layer = Linear(in_features=4, out_features=3, total_bits=8, frac_bits=4)
    layer.create_design("fc").save_to(
        tmp_path, take_vhdl=False, num_mult=num_mult, use_bram=True
    )

    assert sorted(file.name for file in tmp_path.iterdir()) == [
        "bram_dual.v",
        "fc_params.mem",
        "linear_bram_fc.v",
        "mac_bram.v",
        "mac_core.v",
        "mult_dsp_signed.v",
    ]
    words = build_parameter_memory(
        *layer.get_params_quant(), bitwidth=8, num_mult=num_mult
    )
    lines = (tmp_path / "fc_params.mem").read_text().split()
    assert [int(line, 16) for line in lines] == words
    code = (tmp_path / "linear_bram_fc.v").read_text()
    assert '"fc_params.mem"' in code
    assert tmp_path.resolve().as_posix() not in code


def test_bram_flag_needs_the_verilog_export(tmp_path) -> None:
    layer = Linear(in_features=4, out_features=3, total_bits=8, frac_bits=4)
    with pytest.raises(ValueError, match="take_vhdl=False"):
        layer.create_design("fc").save_to(tmp_path, use_bram=True)
