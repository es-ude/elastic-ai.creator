from pathlib import Path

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
        self._stride = self._kernel_size if stride is None else stride

    def get_scaling(self) -> dict[str, int]:
        """Parameters for which the hardware computes the exact floor of the average.

        For a window size of 2^k a shift by k is exact. For other sizes
        the zero points move all values into the non-negative range, where the
        rounded up factor M_Q = ceil(2^shift / in_features) gives exact results
        for all sums up to the largest one, if the rounding error
        e = M_Q * kernel_size - 2^shift fulfills e * largest_sum < 2^shift.
        The smallest such shift is taken, as it also gives the smallest M_Q.
        """
        length = self._kernel_size
        if length & (length - 1) == 0:
            return {"Z_X": 0, "Z_Y": 0, "M_Q": 1, "M_Q_SHIFT": length.bit_length() - 1}
        minimum = -(2 ** (self._total_bits - 1))
        largest_sum = length * (2**self._total_bits - 1)
        shift = 0
        while True:
            factor = -(-(2**shift) // length)
            if (factor * length - 2**shift) * largest_sum < 2**shift:
                break
            shift += 1
        return {
            "Z_X": minimum,
            "Z_Y": minimum,
            "M_Q": factor,
            "M_Q_SHIFT": shift,
        }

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
            raise NotImplementedError("AvgPooling1d is only available in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The Verilog export needs a pathlib.Path")
        load_and_plugin(
            type="avgpooling1d",
            id=self.name,
            params={
                "BITWIDTH_IN": self._total_bits,
                "BITWIDTH_OUT": self._total_bits,
                "NUM_INPUTS": self._in_features,
                "NUM_CHANNELS": self._num_channels,
                "KERNEL_SIZE": self._kernel_size,
                "STRIDE": self._stride,
            }
            | self.get_scaling(),
            packages=["pooling"],
            path2save=destination,
        )
