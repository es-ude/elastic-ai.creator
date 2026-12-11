from pathlib import Path

from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design, Port
from elasticai.creator_plugins.concatenate.utils import load_and_plugin


class Concatenate(Design):
    def __init__(
        self,
        name: str,
        total_bits: int,
        num_channels: int,
        in_features_a: int,
        in_features_b: int,
    ) -> None:
        super().__init__(name)
        self._total_bits = total_bits
        self._num_channels = num_channels
        self._in_features_a = in_features_a
        self._in_features_b = in_features_b

    @property
    def in_feature_num(self) -> int:
        return self._num_channels * (self._in_features_a + self._in_features_b)

    @property
    def out_feature_num(self) -> int:
        return self.in_feature_num

    @property
    def port(self) -> Port:
        return create_port(x_width=self._total_bits, y_width=self._total_bits)

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        if take_vhdl:
            raise NotImplementedError("Concatenate is only available in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The Verilog export needs a pathlib.Path")
        load_and_plugin(
            type="concatenate",
            id=self.name,
            params={
                "BITWIDTH": self._total_bits,
                "NUM_CHANNELS": self._num_channels,
                "NUM_INPUTS_A": self._in_features_a,
                "NUM_INPUTS_B": self._in_features_b,
            },
            packages=["concatenate"],
            path2save=destination,
        )
