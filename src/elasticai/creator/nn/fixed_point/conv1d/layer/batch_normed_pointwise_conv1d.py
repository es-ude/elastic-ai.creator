from typing import Any

from elasticai.creator.nn.fixed_point.conv1d.design import PointwiseConv1dDesign

from .batch_normed_conv1d import BatchNormedConv1d


class BatchNormedPointwiseConv1d(BatchNormedConv1d):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        device: Any = None,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        bn_affine: bool = True,
    ) -> None:
        """Pointwise convolution (kernel size 1) with a batch normalization behind it

        In evaluation mode the normalization is folded into the weights and the bias, so the
        hardware is the one of PointwiseConv1d (POINTWISE_CONV1D_ARRAY / POINTWISE_CONV1D_BRAM).
        """
        super().__init__(
            total_bits=total_bits,
            frac_bits=frac_bits,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias,
            device=device,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
            bn_affine=bn_affine,
        )

    def create_design(self, name: str) -> PointwiseConv1dDesign:  # type: ignore[override]
        if self._signal_length is None:
            raise RuntimeError(
                "The length of the input signal is unknown, run one forward pass first"
            )
        weights, bias = self.get_params_quant()
        return PointwiseConv1dDesign(
            name=name,
            total_bits=self._config.total_bits,
            frac_bits=self._config.frac_bits,
            in_channels=self._conv1d.in_channels,
            out_channels=self._conv1d.out_channels,
            signal_length=self._signal_length,
            weights=[[kernel[0] for kernel in channel] for channel in weights],
            bias=bias,
        )
