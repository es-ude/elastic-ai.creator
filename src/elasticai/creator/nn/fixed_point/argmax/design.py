from pathlib import Path

from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design, Port
from elasticai.creator_plugins.pooling.utils import load_and_plugin


class ArgMax(Design):
    def __init__(self, name: str, total_bits: int, in_features: int) -> None:
        super().__init__(name)
        self._total_bits = total_bits
        self._in_features = in_features

    @property
    def index_bits(self) -> int:
        return max(1, (self._in_features - 1).bit_length())

    @property
    def in_feature_num(self) -> int:
        return self._in_features

    @property
    def out_feature_num(self) -> int:
        return 1

    @property
    def port(self) -> Port:
        return create_port(x_width=self._total_bits, y_width=self.index_bits)

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        if take_vhdl:
            raise NotImplementedError("ArgMax is only available in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The Verilog export needs a pathlib.Path")
        load_and_plugin(
            type="argmax",
            id=self.name,
            params={
                "BITWIDTH_IN": self._total_bits,
                "BITWIDTH_OUT": self.index_bits,
                "NUM_INPUTS": self._in_features,
            },
            packages=["pooling"],
            path2save=destination,
        )
