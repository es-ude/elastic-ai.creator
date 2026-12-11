import torch
from torch import Tensor


class ArgMax(torch.nn.Module):
    def __init__(self) -> None:
        """Index of the largest value, e.g. the predicted class

        The index is always taken over the last dimension, there is no
        parameter for another one. If several values are equal to the maximum,
        the lowest index is returned. The number of input values is taken from
        the last forward pass. The output is an index (int64) and not
        quantized. The layer is not differentiable.
        """
        super().__init__()
        self.in_features: int | None = None

    def forward(self, x: Tensor) -> Tensor:
        """
        :param x: Inputs of the shape (..., in_features)
        :return:  Indices (int64) of the shape (...)
        """
        if x.dim() == 0:
            raise ValueError("Expected inputs with at least one dimension")
        self.in_features = x.shape[-1]
        return torch.argmax(x, dim=-1)
