from torch.nn.modules.utils import _pair

from elasticai.creator.base_modules.maxpool2d import MaxPool2d as MaxPool2dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.vhdl.design.design import Design


class MaxPooling2d(DesignCreatorModule, MaxPool2dBase):
    def __init__(
        self,
        in_features: int | tuple[int, int],
        kernel_size: int | tuple[int, int],
        num_channels: int = 1,
    ) -> None:
        """Max pooling over height and width with non-overlapping windows

        The maximum of fixed-point values is a fixed-point value of the same
        format, so no quantization is needed. Only available in software, there
        is no hardware export.

        :param in_features:     Size of the inputs, (height, width) or one value
        :param kernel_size:     Size and stride of the pooling windows. Samples
                                which do not fill a window are ignored.
        :param num_channels:    Number of channels
        """
        input_size = _pair(in_features)
        window = _pair(kernel_size)
        if any(not 1 <= k <= size for k, size in zip(window, input_size)):
            raise ValueError("kernel_size has to be between 1 and in_features")
        super().__init__(
            in_features=input_size,
            kernel_size=window,
            num_channels=num_channels,
            stride=window,
        )

    def create_design(self, name: str) -> Design:
        raise NotImplementedError("MaxPooling2d is only available in software")
