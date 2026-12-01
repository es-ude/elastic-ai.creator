from elasticai.creator.base_modules.argmax import ArgMax as ArgMaxBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import ArgMax as ArgMaxDesign


class ArgMax(DesignCreatorModule, ArgMaxBase):
    def __init__(self, total_bits: int, in_features: int) -> None:
        """Index of the largest value, e.g. the predicted class

        If several values are equal to the maximum, the lowest index is
        returned. The layer is not differentiable and is meant for inference.
        It is only meant as output stage after a Linear, not for the output of a
        Conv1d: the hardware takes one vector and returns one index, not one per
        channel.

        :param total_bits:      Total number of bits of the inputs
        :param in_features:     Number of input values
        """
        super().__init__(in_features=in_features)
        self._total_bits = total_bits

    def create_design(self, name: str) -> ArgMaxDesign:
        return ArgMaxDesign(
            name=name, total_bits=self._total_bits, in_features=self.in_features
        )
