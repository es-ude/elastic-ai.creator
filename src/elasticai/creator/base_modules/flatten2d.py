import torch
from torch import Tensor


class Flatten2d(torch.nn.Flatten):
    def __init__(self) -> None:
        """Flattens the channels, the height and the width into one dimension

        The values are only rearranged, so there is no quantization. The output
        has the format of the inputs. The shape of the inputs is taken from the
        last forward pass.
        """
        super().__init__(start_dim=1, end_dim=-1)
        self.num_channels: int | None = None
        self.height: int | None = None
        self.width: int | None = None

    def forward(self, x: Tensor) -> Tensor:
        """
        :param x: Inputs of the shape (batch, num_channels, height, width)
        :return:  Outputs of the shape (batch, num_channels * height * width)
        """
        if x.dim() != 4:
            raise ValueError(
                "Expected inputs of the shape (batch, num_channels, height, width), "
                f"got {tuple(x.shape)}"
            )
        self.num_channels, self.height, self.width = x.shape[1:]
        return super().forward(x)
