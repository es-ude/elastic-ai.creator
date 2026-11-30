import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.math_operations import MathOperations

from .design import AvgPooling1d as AvgPooling1dDesign


class AvgPooling1d(DesignCreatorModule):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_features: int,
        num_channels: int = 1,
    ) -> None:
        """Global average pooling over the sequence

        The average is rounded down (floor) to the fixed-point format, which is
        also the format of the inputs.

        :param total_bits:      Total number of bits
        :param frac_bits:       Number of fraction bits
        :param in_features:     Sequence length of the inputs
        :param num_channels:    Number of channels
        """
        super().__init__()
        self._config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
        )
        self._operations = MathOperations(config=self._config)
        self._in_features = in_features
        self._num_channels = num_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Fixed-point inputs of the shape (batch, num_channels, in_features)
        :return:  Averages of the shape (batch, num_channels, 1)
        """
        shape = (self._num_channels, self._in_features)
        if x.dim() != 3 or tuple(x.shape[1:]) != shape:
            raise ValueError(
                f"Expected inputs of the shape (batch, {shape[0]}, {shape[1]}), "
                f"got {tuple(x.shape)}"
            )
        # float64 keeps the floor exact for long sequences and wide formats
        average = x.double().sum(dim=-1, keepdim=True) / self._in_features
        return self._operations.quantize_truncate(average).to(x.dtype)

    def create_design(self, name: str) -> AvgPooling1dDesign:
        return AvgPooling1dDesign(
            name=name,
            total_bits=self._config.total_bits,
            in_features=self._in_features,
            num_channels=self._num_channels,
        )
