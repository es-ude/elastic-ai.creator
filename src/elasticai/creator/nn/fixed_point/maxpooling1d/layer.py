from elasticai.creator.base_modules.maxpool1d import MaxPool1d as MaxPool1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import MaxPooling1d as MaxPooling1dDesign


class MaxPooling1d(DesignCreatorModule, MaxPool1dBase):
    def __init__(
        self,
        total_bits: int,
        in_features: int,
        kernel_size: int,
        num_channels: int = 1,
    ) -> None:
        """Max pooling over the sequence with non-overlapping windows

        The maximum of fixed-point values is a fixed-point value of the same
        format, so no quantization is needed and no number of fraction bits.

        :param total_bits:      Total number of bits
        :param in_features:     Sequence length of the inputs
        :param kernel_size:     Size and stride of the pooling windows. Samples
                                which do not fill a window are ignored.
        :param num_channels:    Number of channels
        """
        if not 1 <= kernel_size <= in_features:
            raise ValueError("kernel_size has to be between 1 and in_features")
        super().__init__(
            in_features=in_features,
            kernel_size=kernel_size,
            num_channels=num_channels,
            stride=kernel_size,
        )
        self._total_bits = total_bits

    def create_design(self, name: str) -> MaxPooling1dDesign:
        return MaxPooling1dDesign(
            name=name,
            total_bits=self._total_bits,
            in_features=self.in_features,
            num_channels=self.num_channels,
            kernel_size=int(self.kernel_size),  # type: ignore
        )
