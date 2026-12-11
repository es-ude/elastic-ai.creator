from torch import Size, Tensor

from elasticai.creator.base_modules.concatenate import Concatenate as ConcatenateBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import Concatenate as ConcatenateDesign


class Concatenate(DesignCreatorModule, ConcatenateBase):
    def __init__(self, total_bits: int, dim: int = -1) -> None:
        """Concatenates two tensors along one dimension

        The values are only joined, so no quantization is needed. Both inputs
        have to be in the same fixed-point format. The hardware design joins
        the last dimension of inputs of the shape (batch, in_features) or
        (batch, num_channels, in_features). The shapes are taken from the last
        forward pass.

        :param total_bits:  Total number of bits
        :param dim:         Dimension along which the inputs are joined
        """
        super().__init__(dim=dim)
        self._total_bits = total_bits
        self._shapes: tuple[Size, Size] | None = None

    def forward(self, inputs1: Tensor, inputs2: Tensor) -> Tensor:
        output = super().forward(inputs1, inputs2)
        self._shapes = (inputs1.shape, inputs2.shape)
        return output

    def create_design(self, name: str) -> ConcatenateDesign:
        if self._shapes is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        shape_a, shape_b = self._shapes
        if len(shape_a) not in (2, 3):
            raise NotImplementedError(
                "The hardware needs inputs of the shape (batch, in_features) "
                "or (batch, num_channels, in_features)"
            )
        if self.dim not in (-1, len(shape_a) - 1):
            raise NotImplementedError(
                f"The hardware only joins the last dimension, got dim={self.dim}"
            )
        num_channels = shape_a[1] if len(shape_a) == 3 else 1
        return ConcatenateDesign(
            name=name,
            total_bits=self._total_bits,
            num_channels=num_channels,
            in_features_a=shape_a[-1],
            in_features_b=shape_b[-1],
        )
