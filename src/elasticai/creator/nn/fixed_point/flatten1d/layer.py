from elasticai.creator.base_modules.flatten import Flatten as FlattenBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import Flatten1d as Flatten1dDesign


class Flatten1d(DesignCreatorModule, FlattenBase):
    def __init__(
        self, total_bits: int, in_features: int, num_channels: int = 1
    ) -> None:
        """Flattens the channels and the sequence into one dimension

        :param total_bits:      Total number of bits
        :param in_features:     Sequence length of the inputs
        :param num_channels:    Number of channels
        """
        super().__init__(in_features=in_features, num_channels=num_channels)
        self._total_bits = total_bits

    def create_design(self, name: str) -> Flatten1dDesign:
        return Flatten1dDesign(
            name=name,
            total_bits=self._total_bits,
            in_features=self.in_features,
            num_channels=self.num_channels,
        )
