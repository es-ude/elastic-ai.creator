import torch
from torch import Tensor


class Flatten(torch.nn.Flatten):
    def __init__(self, in_features: int, num_channels: int = 1) -> None:
        """Flattens the channels and the sequence into one dimension

        The values are only rearranged, so there is no quantization. The output
        has the format of the inputs.
        """
        super().__init__(start_dim=1, end_dim=-1)
        self.in_features = in_features
        self.num_channels = num_channels

    def forward(self, x: Tensor) -> Tensor:
        """
        :param x: Inputs of the shape (batch, num_channels, in_features)
        :return:  Outputs of the shape (batch, num_channels * in_features)
        """
        shape = (self.num_channels, self.in_features)
        if x.dim() != 3 or tuple(x.shape[1:]) != shape:
            raise ValueError(
                f"Expected inputs of the shape (batch, {shape[0]}, {shape[1]}), "
                f"got {tuple(x.shape)}"
            )
        return super().forward(x)
