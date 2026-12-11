from typing import cast

import pytest
import torch

from elasticai.creator.file_generation.in_memory_path import InMemoryFile, InMemoryPath
from elasticai.creator.nn.identity.layer import BufferedIdentity, BufferlessIdentity


def test_buffered_identity_generates_correct_vhdl_code() -> None:
    expected = """library ieee;
use ieee.std_logic_1164.all;


entity identity is
    port (
        enable : in std_logic;
        clock  : in std_logic;
        x_address : out std_logic_vector(3-1 downto 0);
        y_address : in std_logic_vector(3-1 downto 0);
        x   : in std_logic_vector(16-1 downto 0);
        y  : out std_logic_vector(16-1 downto 0);
        done   : out std_logic
    );
end identity;

architecture rtl of identity is
begin
    y <= x;
    done <= enable;
    x_address <= y_address;
end rtl;
""".splitlines()
    identity = BufferedIdentity(num_input_features=6, total_bits=16)
    build_path = InMemoryPath("build", parent=None)
    design = identity.create_design("identity")
    design.save_to(build_path)
    actual = cast(InMemoryFile, build_path["identity"]).text
    assert actual == expected


def test_bufferless_identity_generates_correct_vhdl_code() -> None:
    expected = """library ieee;
use ieee.std_logic_1164.all;


entity identity is
    port (
        enable : in std_logic;
        clock  : in std_logic;
        x   : in std_logic_vector(8-1 downto 0);
        y  : out std_logic_vector(8-1 downto 0);
    );
end identity;

architecture rtl of identity is
begin
    y <= x;
end rtl;
""".splitlines()
    identity = BufferlessIdentity(total_bits=8)
    build_path = InMemoryPath("build", parent=None)
    design = identity.create_design("identity")
    design.save_to(build_path)
    actual = cast(InMemoryFile, build_path["identity"]).text
    assert actual == expected


def test_identities_take_the_number_of_features_from_the_forward_pass() -> None:
    layers = [BufferedIdentity(total_bits=8), BufferlessIdentity(total_bits=8)]
    for layer in layers:
        layer(torch.zeros(4, 3, 2))

        design = layer.create_design("identity")

        assert design.in_feature_num == 6
        assert design.out_feature_num == 6


def test_identities_need_a_forward_pass_for_the_verilog_export(tmp_path) -> None:
    for layer in (BufferedIdentity(total_bits=8), BufferlessIdentity(total_bits=8)):
        with pytest.raises(RuntimeError):
            layer.create_design("identity").save_to(tmp_path, take_vhdl=False)


def test_identities_generate_verilog_with_the_number_of_features(tmp_path) -> None:
    for layer in (BufferedIdentity(total_bits=8), BufferlessIdentity(total_bits=8)):
        layer(torch.zeros(1, 7))
        layer.create_design("same").save_to(tmp_path, take_vhdl=False)

        text = (tmp_path / "identity_same.v").read_text()
        assert "module IDENTITY_SAME" in text
        assert "parameter integer BITWIDTH_IN = 8" in text
        assert "parameter integer BITWIDTH_OUT = 8" in text
        assert "parameter integer NUM_INPUTS = 7" in text
