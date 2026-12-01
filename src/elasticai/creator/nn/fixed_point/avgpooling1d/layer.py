from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.avgpool1d import AvgPool1d as AvgPool1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.math_operations import MathOperations

from .design import AvgPooling1d as AvgPooling1dDesign


class AvgPooling1d(DesignCreatorModule, AvgPool1dBase):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_features: int,
        num_channels: int = 1,
    ) -> None:
        """Global average pooling over the sequence

        The average is rounded down (floor) to the fixed-point format, which is
        also the format of the inputs.

        :param total_bits:      Total number of bits
        :param frac_bits:       Number of fraction bits
        :param in_features:     Sequence length of the inputs
        :param num_channels:    Number of channels
        """
        config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
        )
        super().__init__(
            operations=MathOperations(config=config),
            in_features=in_features,
            num_channels=num_channels,
        )
        self._config = config

    def create_design(self, name: str) -> AvgPooling1dDesign:
        return AvgPooling1dDesign(
            name=name,
            total_bits=self._config.total_bits,
            in_features=self.in_features,
            num_channels=self.num_channels,
        )
