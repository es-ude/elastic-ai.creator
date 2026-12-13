from pathlib import Path
from typing import Any

from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design, Port
from elasticai.creator_plugins.pooling.utils import load_and_plugin


class AvgPooling1d(Design):
    def __init__(
        self,
        name: str,
        total_bits: int,
        in_features: int,
        num_channels: int,
        kernel_size: int | None = None,
        stride: int | None = None,
    ) -> None:
        super().__init__(name)
        self._total_bits = total_bits
        self._in_features = in_features
        self._num_channels = num_channels
        self._kernel_size = in_features if kernel_size is None else kernel_size
        if self._kernel_size & (self._kernel_size - 1) != 0:
            raise NotImplementedError(
                "The hardware needs a window size which is a power of two, "
                f"got {self._kernel_size}"
            )
        self._stride = self._kernel_size if stride is None else stride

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

    def pooling_for(self, conv: Any) -> tuple[int, int, int] | None:
        """Mode, window size and step, if the Verilog convolution `conv` can do this pooling.

        The convolution pools while it computes. That needs the same bit width, the
        number of channels and the length of the output of the convolution.
        """
        if (
            self._total_bits != conv.total_bits
            or self._num_channels != conv.out_channels
            or self._in_features != conv.output_signal_length
        ):
            return None
        return 2, self._kernel_size, self._stride

    def save_to(self, destination: SavablePath | Path, take_vhdl: bool = True) -> None:
        if take_vhdl:
            raise NotImplementedError("AvgPooling1d is only available in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The Verilog export needs a pathlib.Path")
        load_and_plugin(
            type="avgpooling1d",
            id=self.name,
            params={
                "BITWIDTH": self._total_bits,
                "NUM_INPUTS": self._in_features,
                "NUM_CHANNELS": self._num_channels,
                "KERNEL_SIZE": self._kernel_size,
                "STRIDE": self._stride,
            },
            packages=["pooling"],
            path2save=destination,
        )
