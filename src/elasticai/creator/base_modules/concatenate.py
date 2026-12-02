import torch
from torch import Tensor


class Concatenate(torch.nn.Module):
    def __init__(self, dim: int = -1) -> None:
        """Concatenates two tensors along one dimension

        The values are only joined, so there is no quantization. Both inputs
        should already have the same format.
        """
        super().__init__()
        self.dim = dim

    def forward(self, inputs1: Tensor, inputs2: Tensor) -> Tensor:
        return torch.cat((inputs1, inputs2), dim=self.dim)
