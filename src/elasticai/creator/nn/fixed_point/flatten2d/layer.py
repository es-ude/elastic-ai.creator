from elasticai.creator.base_modules.flatten2d import Flatten2d as FlattenBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.vhdl.design.design import Design


class Flatten2d(DesignCreatorModule, FlattenBase):
    def __init__(self) -> None:
        """Flattens the channels, the height and the width into one dimension

        The values are only rearranged, so no quantization is needed. Only
        available in software, there is no hardware export.
        """
        super().__init__()

    def create_design(self, name: str) -> Design:
        raise NotImplementedError("Flatten2d is only available in software")
