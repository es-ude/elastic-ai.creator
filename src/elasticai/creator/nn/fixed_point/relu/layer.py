from elasticai.creator.base_modules.relu import ReLU as ReLUBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import ReLU as ReLUDesign


class ReLU(DesignCreatorModule, ReLUBase):
    def __init__(self, total_bits: int, inplace: bool = False) -> None:
        """Quantized ReLU activation function
        :param total_bits:          Total number of bits
        :param inplace:             Overwrite the inputs instead of creating a new tensor
        """
        super().__init__(inplace=inplace)
        self._total_bits = total_bits

    def create_design(self, name: str) -> ReLUDesign:
        return ReLUDesign(name=name, total_bits=self._total_bits)
