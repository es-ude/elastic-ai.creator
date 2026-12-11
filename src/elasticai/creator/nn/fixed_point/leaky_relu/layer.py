from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.base_modules.leaky_relu import LeakyReLU as LeakyReLUBase
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.nn.fixed_point.math_operations import MathOperations

from .design import LeakyReLU as LeakyReLUDesign


class LeakyReLU(DesignCreatorModule, LeakyReLUBase):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        negative_slope: float = 0.25,
        inplace: bool = False,
    ) -> None:
        """Quantized Activation Function for Leaky ReLU
        :param total_bits:          Total number of bits
        :param frac_bits:           Number of fractional bits
        :param negative_slope:      Slope for negative inputs
        :param inplace:             Overwrite the inputs instead of creating a new tensor
        """
        self._params = FxpParams(
            total_bits=total_bits, frac_bits=frac_bits, signed=True
        )
        self._config = FxpArithmetic(self._params)
        super().__init__(
            mathops=MathOperations(config=self._config),
            negative_slope=negative_slope,
            inplace=inplace,
        )
        self._total_bits = total_bits
        self._frac_bits = frac_bits

    def get_params(self) -> list[float]:
        return [self.negative_slope]

    def get_params_quant(self) -> list[int]:
        weights = self.get_params()
        q_weights = list(map(self._config.cut_as_integer, weights))  # type: ignore
        return q_weights

    def create_design(self, name: str) -> LeakyReLUDesign:
        return LeakyReLUDesign(
            name=name,
            total_bits=self._total_bits,
            frac_bits=self._frac_bits,
            weights=self.get_params_quant(),
        )
