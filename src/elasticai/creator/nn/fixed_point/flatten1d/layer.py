from elasticai.creator.base_modules.flatten1d import Flatten1d as FlattenBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import Flatten1d as Flatten1dDesign


class Flatten1d(DesignCreatorModule, FlattenBase):
    def __init__(self, total_bits: int) -> None:
        """Flattens the channels and the sequence into one dimension

        :param total_bits:      Total number of bits
        """
        super().__init__()
        self._total_bits = total_bits

    def create_design(self, name: str) -> Flatten1dDesign:
        if self.in_features is None or self.num_channels is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        return Flatten1dDesign(
            name=name,
            total_bits=self._total_bits,
            in_features=self.in_features,
            num_channels=self.num_channels,
        )
