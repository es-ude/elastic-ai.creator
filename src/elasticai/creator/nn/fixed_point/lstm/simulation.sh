#!/bin/bash

## analyze files in an order that makes sure dependencies are analyzed before their depending units
## this could be done, e.g. by using post-order traversal in case we have a dependency tree

PROJECT_ROOT="$(python -c 'from elasticai.creator.file_generation import find_project_root; print(find_project_root().as_posix())')" || exit 1
cd "$PROJECT_ROOT" || exit 1

mkdir -p build/ghdl
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/fp_linear_0/*_rom.vhd
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/lstm_cell/*_rom_*.vhd
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/lstm_cell/*_ram_*.vhd
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/fp_linear_0/fp_linear_0.vhd

ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/lstm_cell/*cell_hard*.vhd
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/lstm_cell/lstm_cell.vhd
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network/lstm_network.vhd
ghdl -a --workdir=build/ghdl -fsynopsys build/lstm_network_tb.vhd

ghdl -r --workdir=build/ghdl -fsynopsys lstm_network_tb
