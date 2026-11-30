from pathlib import Path

from elasticai.creator.file_generation.on_disk_path import OnDiskPath
from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.file_generation.template import (
    InProjectTemplate,
    module_to_package,
)
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design, Port
from elasticai.creator.vhdl.fxp_deprecation import warn_fxp_vhdl_deprecated
from elasticai.creator_plugins.act_func.utils import load_and_plugin


class LeakyReLU(Design):
    def __init__(
        self, name: str, total_bits: int, frac_bits: int, weights: list[int]
    ) -> None:
        super().__init__(name)
        self._total_bits = total_bits
        self._frac_bits = frac_bits
        self._weights = weights

    @property
    def port(self) -> Port:
        return create_port(x_width=self._total_bits, y_width=self._total_bits)

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        if len(self._weights) > 1:
            raise NotImplementedError("Actual layer only supports one weight")

        def _save_to_vhdl(destination: SavablePath) -> None:
            template = InProjectTemplate(
                package=module_to_package(self.__module__),
                file_name="leaky_relu.tpl.vhd",
                parameters=dict(
                    layer_name=self.name,
                    data_width=str(self._total_bits),
                    frac_width=str(self._frac_bits),
                    scaling=str(self._weights[0]),
                ),
            )
            destination.create_subpath(self.name).as_file(".vhd").write(template)

        def _save_to_verilog(destination: Path):
            load_and_plugin(
                type="prelu",
                id=self.name,
                params={
                    "BITWIDTH_IN": self._total_bits,
                    "BITWIDTH_OUT": self._total_bits,
                    "FRACWIDTH": self._frac_bits,
                    "SCALING": self._weights[0],
                },
                packages=["act_func"],
                path2save=destination,
            )

        if take_vhdl:
            warn_fxp_vhdl_deprecated(self.name)
            if isinstance(destination, Path):
                destination = OnDiskPath(
                    destination.name, parent=destination.parent.as_posix()
                )
            _save_to_vhdl(destination)
        else:
            if not isinstance(destination, Path):
                raise TypeError("The Verilog export needs a pathlib.Path")
            _save_to_verilog(destination)
