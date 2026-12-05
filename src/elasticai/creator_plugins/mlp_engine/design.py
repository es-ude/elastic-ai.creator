from pathlib import Path
from typing import Any

import torch

from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.design.ports import Port

from .model import sequential_parameters
from .utils import load_and_plugin


class MlpEngineDesign(Design):
    def __init__(
        self,
        sequential: torch.nn.Sequential,
        name: str,
        num_mult: int = 4,
        use_bram: bool = False,
        use_lut_mult: bool = False,
        acc_width: int | None = None,
        activation: tuple[list[int], list[int]] | None = None,
    ) -> None:
        """Verilog design of a Sequential on one MLP engine for all its layers

        :param sequential:  Linear layers, each optionally followed by one
                            activation (see sequential_parameters)
        :param name:        Name of the engine, the generated files and modules
                            carry it as suffix
        :param num_mult:    Number of multipliers of the engine
        :param use_bram:    Parameters in a dual port BRAM (NUM_MULT values per word)
                            instead of a ROM of logic cells
        :param use_lut_mult: Multipliers in logic cells instead of DSP slices
        :param acc_width:   Bits of the accumulator, at least 2 * total_bits (default:
                        2 * total_bits plus the oversize estimated from the weights)
        :param activation:  Step function which replaces the first activation
        """
        super().__init__(name)
        self._memory = "bram" if use_bram else "array"
        self._use_lut_mult = use_lut_mult
        self._params: dict[str, Any] = sequential_parameters(
            sequential, num_mult=num_mult, acc_width=acc_width, activation=activation
        )

    @property
    def in_feature_num(self) -> int:
        return self._params["LAYER_DIMS"][0]

    @property
    def out_feature_num(self) -> int:
        return self._params["LAYER_DIMS"][-1]

    @property
    def module_name(self) -> str:
        return f"MLP_ENGINE_{self._memory.upper()}_{self.name.upper()}"

    @property
    def port(self) -> Port:
        width = self._params["BITWIDTH"]
        return create_port(x_width=width, y_width=width)

    def save_to(
        self,
        destination: SavablePath | Path,
        take_vhdl: bool = True,
        shared_destination: Path | None = None,
    ) -> None:
        """Writes the engine, its memory and activation to destination.

        The multiplier (and the adders or the BRAM) are the same for all engines
        and go to shared_destination, which is destination by default.

        :param destination: Folder of the generated files (pathlib.Path)
        :param take_vhdl: Has to be False, the MLP engine exists only in Verilog
        :param shared_destination: Folder for the multiplier, the adders and the BRAM
            (default: destination)
        """
        if take_vhdl:
            raise NotImplementedError("The MLP engine exists only in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The MLP engine needs a pathlib.Path")
        load_and_plugin(
            type=f"mlp_engine_{self._memory}",
            id=self.name,
            params=self._params,
            packages=["mlp_engine"],
            path2save=destination,
            use_lut_mult=self._use_lut_mult,
            path2shared=shared_destination,
        )


def create_design(
    sequential: torch.nn.Sequential, name: str, **options: Any
) -> MlpEngineDesign:
    return MlpEngineDesign(sequential, name, **options)
