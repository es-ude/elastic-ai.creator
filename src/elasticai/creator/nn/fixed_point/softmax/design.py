from pathlib import Path

from elasticai.creator.file_generation.savable import Path as SavablePath
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design, Port
from elasticai.creator_plugins.softmax.utils import load_and_plugin


class Softmax(Design):
    def __init__(
        self,
        name: str,
        total_bits: int,
        in_features: int,
        num_rows: int,
        bits_exp: int,
        bits_recip: int,
        recip_addr: int,
        shift: int,
        lut_exp: list[int],
        lut_recip: list[int],
    ) -> None:
        super().__init__(name)
        self._total_bits = total_bits
        self._in_features = in_features
        self._num_rows = num_rows
        self._bits_exp = bits_exp
        self._bits_recip = bits_recip
        self._recip_addr = recip_addr
        self._shift = shift
        self._lut_exp = lut_exp
        self._lut_recip = lut_recip

    @property
    def in_feature_num(self) -> int:
        return self._num_rows * self._in_features

    @property
    def out_feature_num(self) -> int:
        return self._num_rows * self._in_features

    @property
    def port(self) -> Port:
        return create_port(x_width=self._total_bits, y_width=self._total_bits)

    def save_to(
        self,
        destination: SavablePath | Path,
        take_vhdl: bool = True,
        use_lut_mult: bool = False,
        shared_destination: Path | None = None,
    ) -> None:
        """Saving the Hardware design to local folder.
        :param destination:         Folder of the Verilog files (pathlib.Path)
        :param take_vhdl:           Has to be False, Softmax is only available in Verilog
        :param use_lut_mult:        Multiplier in logic cells instead of the DSP slices,
                                    for FPGAs without hardware multipliers
        :param shared_destination:  Folder for the multiplier and the adders,
                                    which are the same for all layers
        """
        if take_vhdl:
            raise NotImplementedError("Softmax is only available in Verilog")
        if not isinstance(destination, Path):
            raise TypeError("The Verilog export needs a pathlib.Path")
        load_and_plugin(
            type="softmax",
            id=self.name,
            params={
                "BITWIDTH_IN": self._total_bits,
                "BITWIDTH_OUT": self._total_bits,
                "NUM_INPUTS": self._in_features,
                "NUM_ROWS": self._num_rows,
                "BITS_EXP": self._bits_exp,
                "BITS_RECIP": self._bits_recip,
                "RECIP_ADDR": self._recip_addr,
                "SHIFT": self._shift,
                "Z_Y": 0,
                "LUT_EXP": self._lut_exp,
                "LUT_RECIP": self._lut_recip,
            },
            packages=["softmax"],
            path2save=destination,
            use_lut_mult=use_lut_mult,
            path2shared=shared_destination,
        )
