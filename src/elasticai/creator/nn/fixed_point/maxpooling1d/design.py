from pathlib import Path

from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design, Port
from elasticai.creator_plugins.pooling.utils import load_and_plugin


class MaxPooling1d(Design):
    def __init__(
        self,
        name: str,
        total_bits: int,
        in_features: int,
        num_channels: int,
        kernel_size: int,
        stride: int | None = None,
    ) -> None:
        super().__init__(name)
        self._total_bits = total_bits
        self._in_features = in_features
        self._num_channels = num_channels
        self._kernel_size = kernel_size
        self._stride = kernel_size if stride is None else stride

    @property
    def in_feature_num(self) -> int:
        return self._num_channels * self._in_features

    @property
    def out_feature_num(self) -> int:
        return self._num_channels * (
            (self._in_features - self._kernel_size) // self._stride + 1
        )

    @property
    def port(self) -> Port:
        return create_port(x_width=self._total_bits, y_width=self._total_bits)

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        if take_vhdl:
            raise NotImplementedError("MaxPooling1d is only available in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The Verilog export needs a pathlib.Path")
        load_and_plugin(
            type="maxpooling1d",
            id=self.name,
            params={
                "BITWIDTH_IN": self._total_bits,
                "BITWIDTH_OUT": self._total_bits,
                "NUM_INPUTS": self._in_features,
                "NUM_CHANNELS": self._num_channels,
                "KERNEL_SIZE": self._kernel_size,
                "STRIDE": self._stride,
            },
            packages=["pooling"],
            path2save=destination,
        )
