import torch
from torch import Tensor


class Flatten1d(torch.nn.Flatten):
    def __init__(self) -> None:
        """Flattens the channels and the sequence into one dimension

        The values are only rearranged, so there is no quantization. The output
        has the format of the inputs. The number of channels and the length of
        the sequence are taken from the last forward pass.
        """
        super().__init__(start_dim=1, end_dim=-1)
        self.in_features: int | None = None
        self.num_channels: int | None = None

    def forward(self, x: Tensor) -> Tensor:
        """
        :param x: Inputs of the shape (batch, num_channels, in_features)
        :return:  Outputs of the shape (batch, num_channels * in_features)
        """
        if x.dim() != 3:
            raise ValueError(
                "Expected inputs of the shape (batch, num_channels, in_features), "
                f"got {tuple(x.shape)}"
            )
        self.num_channels, self.in_features = x.shape[1], x.shape[2]
        return super().forward(x)
