from typing import Callable

from torch import Tensor
from torch.nn import Module

from elasticai.creator.arithmetic import FxpParams

from .quantize_to_fixed_point import (
    fxp_params_as_tensors,
    quantize_to_fxp_hte,
    quantize_to_fxp_stochastic,
)


def get_quantize_to_fixed_point(
    func: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
) -> tuple[type[Module], type[Module]]:
    class QuantizeToFixedPoint(Module):
        def __init__(self, config: FxpParams):
            super().__init__()
            resolution, minimum, maximum = fxp_params_as_tensors(config)
            self.register_buffer("minimum_as_rational", minimum)
            self.register_buffer("maximum_as_rational", maximum)
            self.register_buffer("resolution_per_int", resolution)

        @staticmethod
        def forward(x: Tensor) -> Tensor:
            return x

        def right_inverse(self, x: Tensor) -> Tensor:
            return func(
                x,
                self.resolution_per_int,
                self.minimum_as_rational,
                self.maximum_as_rational,
            )

    class QuantizeToFixedPointSTE(Module):
        def __init__(self, config: FxpParams):
            super().__init__()
            resolution, minimum, maximum = fxp_params_as_tensors(config)
            self.register_buffer("minimum_as_rational", minimum)
            self.register_buffer("maximum_as_rational", maximum)
            self.register_buffer("resolution_per_int", resolution)

        def forward(self, x: Tensor) -> Tensor:
            return func(
                x,
                self.resolution_per_int,
                self.minimum_as_rational,
                self.maximum_as_rational,
            )

        def right_inverse(self, x: Tensor) -> Tensor:
            return x

    return QuantizeToFixedPoint, QuantizeToFixedPointSTE


(QuantizeParamToFixedPointHTE, QuantizeParamSTEToFixedPointHTE) = (
    get_quantize_to_fixed_point(quantize_to_fxp_hte)
)
(QuantizeParamToFixedPointStochastic, QuantizeParamSTEToFixedPointStochastic) = (
    get_quantize_to_fixed_point(quantize_to_fxp_stochastic)
)


class QuantizeTensorToFixedPointHTE(QuantizeParamSTEToFixedPointHTE):
    """
    This Modules can be used for Tensor quantization
    """


class QuantizeTensorToFixedPointStochastic(QuantizeParamSTEToFixedPointStochastic):
    """
    This Modules can be used for Tensor quantization
    """
