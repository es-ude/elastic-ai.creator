import torch

from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import ArgMax as ArgMaxDesign


class ArgMax(DesignCreatorModule):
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
        super().__init__()
        self._total_bits = total_bits
        self._in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Inputs of the shape (..., in_features)
        :return:  Indices (int64) of the shape (...)
        """
        if x.dim() == 0 or x.shape[-1] != self._in_features:
            raise ValueError(
                f"Expected {self._in_features} values in the last dimension, "
                f"got {tuple(x.shape)}"
            )
        return torch.argmax(x, dim=-1)

    def create_design(self, name: str) -> ArgMaxDesign:
        return ArgMaxDesign(
            name=name, total_bits=self._total_bits, in_features=self._in_features
        )
