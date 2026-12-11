from typing import cast

import elasticai.creator.nn.fixed_point as nn_creator
from elasticai.creator.file_generation.in_memory_path import InMemoryFile, InMemoryPath


def test_vhdl_code_matches_expected_prelu() -> None:
    expected = """-- //////////////////////////////////////////////////////////////////////////////////
-- Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
-- Engineer:        AE
--
-- Create Date:     29.09.2026, 20:37
-- Last modified:   29.09.2026, 20:37
-- Module Name:     Leaky ReLU-Activation Function for DNN
-- Target Devices:  ASIC / FPGA
-- Tool Versions:   1v0
-- Processing:      MULT-based Processing
-- Dependencies:    None
--
-- State: 	        Works!
-- Improvements:    None
-- Parameters:      DATA_WIDTH --> Bitwidth of input data
--                  FRAC_WIDTH --> Bitwidth of the fraction
--                  SCALING --> Fixed point value of negative scaling
-- ////////////////////////////////////////////////////////////////////////////////

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity lrelu is
    generic (
        DATA_WIDTH  : integer := 8;
        FRAC_WIDTH  : integer := 5;
        SCALING     : integer := 1
    );
    port (
        enable : in std_logic;
        clock  : in std_logic;
    	x      : in std_logic_vector(DATA_WIDTH-1 downto 0);
    	y      : out std_logic_vector(DATA_WIDTH-1 downto 0)
    );
end entity lrelu;

architecture rtl of lrelu is
    signal fxp_input : signed(DATA_WIDTH-1 downto 0) := (others=>'0');
    signal fxp_output : signed(DATA_WIDTH-1 downto 0) := (others=>'0');
    signal mult_result : signed(2*DATA_WIDTH-1 downto 0);
begin
    fxp_input <= signed(x);
    y <= std_logic_vector(fxp_output);

    process (fxp_input)
    begin
        if (enable = '0') then
            fxp_output <= to_signed(0, DATA_WIDTH);
        else
            if fxp_input < 0 then
                mult_result <= fxp_input * to_signed(SCALING, DATA_WIDTH);
                fxp_output  <= mult_result(FRAC_WIDTH + DATA_WIDTH - 1 downto FRAC_WIDTH);
            else
                fxp_output <= fxp_input;
            end if;
        end if;
    end process;
end architecture rtl;
""".splitlines()
    actfunc = nn_creator.LeakyReLU(
        total_bits=8,
        frac_bits=5,
        negative_slope=2**-5,
    )
    build_path = InMemoryPath("build", parent=None)
    design = actfunc.create_design("lrelu")
    design.save_to(build_path)
    actual = cast(InMemoryFile, build_path["lrelu"]).text
    for text in actual:
        print(text)
    assert actual == expected
