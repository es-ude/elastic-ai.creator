from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.avgpool1d import AvgPool1d as AvgPool1dBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.math_operations import MathOperations

from .design import AvgPooling1d as AvgPooling1dDesign


class AvgPooling1d(DesignCreatorModule, AvgPool1dBase):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        kernel_size: int | None = None,
        stride: int | None = None,
    ) -> None:
        """Average pooling over the sequence without padding

        The average is rounded down (floor) to the fixed-point format, which is
        also the format of the inputs. Values which do not fill a window are
        ignored. The sequence length and the number of channels are taken from the
        first forward pass. The hardware only supports window sizes which are a
        power of two, as it averages with a shift.

        :param total_bits:      Total number of bits
        :param frac_bits:       Number of fraction bits
        :param kernel_size:     Size of the windows, default: the whole sequence
                                (global average)
        :param stride:          Step between two windows, default: kernel_size
                                (non-overlapping windows)
        """
        config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
        )
        super().__init__(
            mathops=MathOperations(config=config),
            kernel_size=kernel_size,
            stride=stride,
        )
        self._config = config

    def create_design(self, name: str) -> AvgPooling1dDesign:
        if self.in_features is None or self.num_channels is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        return AvgPooling1dDesign(
            name=name,
            total_bits=self._config.total_bits,
            in_features=self.in_features,
            num_channels=self.num_channels,
            kernel_size=self.window,
            stride=self.step,
        )
