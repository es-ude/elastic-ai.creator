import torch

from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import Flatten1d as Flatten1dDesign


class Flatten1d(DesignCreatorModule, torch.nn.Flatten):
    def __init__(
        self, total_bits: int, in_features: int, num_channels: int = 1
    ) -> None:
        """Flattens the channels and the sequence into one dimension

        :param total_bits:      Total number of bits
        :param in_features:     Sequence length of the inputs
        :param num_channels:    Number of channels
        """
        super().__init__(start_dim=1, end_dim=-1)
        self._total_bits = total_bits
        self._in_features = in_features
        self._num_channels = num_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Inputs of the shape (batch, num_channels, in_features)
        :return:  Outputs of the shape (batch, num_channels * in_features)
        """
        shape = (self._num_channels, self._in_features)
        if x.dim() != 3 or tuple(x.shape[1:]) != shape:
            raise ValueError(
                f"Expected inputs of the shape (batch, {shape[0]}, {shape[1]}), "
                f"got {tuple(x.shape)}"
            )
        return super().forward(x)

    def create_design(self, name: str) -> Flatten1dDesign:
        return Flatten1dDesign(
            name=name,
            total_bits=self._total_bits,
            in_features=self._in_features,
            num_channels=self._num_channels,
        )
