from typing import Any

from elasticai.creator.nn.fixed_point.conv1d.design import PointwiseConv1dDesign

from .conv1d import Conv1d


class PointwiseConv1d(Conv1d):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        """1d convolution with a kernel of size 1 and fixed-point weights, bias and outputs

        It mixes the channels at each position and does not look at the neighbours. The
        Verilog hardware is POINTWISE_CONV1D_ARRAY / POINTWISE_CONV1D_BRAM. The length of
        the input signal is taken from the first forward pass.
        """
        super().__init__(
            total_bits=total_bits,
            frac_bits=frac_bits,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def create_design(self, name: str) -> PointwiseConv1dDesign:  # type: ignore[override]
        if self._signal_length is None:
            raise RuntimeError(
                "The length of the input signal is unknown, run one forward pass first"
            )
        weights = self._mathops.quantize(self.weight)[:, :, 0].tolist()
        bias = (
            [0.0] * self.out_channels
            if self.bias is None
            else self._mathops.quantize(self.bias).tolist()
        )
        return PointwiseConv1dDesign(
            name=name,
            total_bits=self._config.total_bits,
            frac_bits=self._config.frac_bits,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            signal_length=self._signal_length,
            weights=[[self._config.cut_as_integer(w) for w in row] for row in weights],
            bias=[self._config.cut_as_integer(b) for b in bias],
        )
