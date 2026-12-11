import math

import torch

from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator_plugins.softmax.src.softmax import MAX_BITS, recip_table

from .design import Softmax as SoftmaxDesign


def exp_table(total_bits: int, frac_bits: int, exp_frac_bits: int) -> list[int]:
    """Rounded values of exp(-u * 2^-frac_bits) * 2^exp_frac_bits for u = 0, 1, ...

    The table ends before the first value which rounds to 0, at the latest after
    2^total_bits values.
    """
    table = []
    for distance in range(2**total_bits):
        value = math.floor(
            math.exp(-distance * 2.0**-frac_bits) * 2**exp_frac_bits + 0.5
        )
        if value == 0:
            break
        table.append(value)
    return table


class Softmax(DesignCreatorModule):
    def __init__(
        self,
        total_bits: int,
        frac_bits: int,
        num_rows: int = 1,
        exp_frac_bits: int | None = None,
        recip_addr_bits: int | None = None,
    ) -> None:
        """Softmax over the last dimension, computed as the hardware does

        Both tables are precomputed. The maximum of each row is subtracted and
        exp is looked up in a table e with exp_frac_bits fraction bits. The sum
        S of the row is normalized to 2^p * (1 + f), the reciprocal of 1 + f is
        looked up in a table r with 2^recip_addr_bits entries, rounded up. Each
        output is floor(e * r / 2^(G - frac_bits + p)) with G = frac_bits + 4,
        saturated to the fixed-point format of the inputs. No divider is needed.
        The result is at most 1 step below and 0.25 steps above the exact
        softmax. The layer is not differentiable and is meant for inference.

        :param total_bits:      Total number of bits of inputs and outputs
        :param frac_bits:       Number of fraction bits of inputs and outputs
                                (the number of values in one row is taken from the
                                first forward pass)
        :param num_rows:        Number of rows the hardware processes in one run,
                                taken from DATA_IN in the order of torch.flatten
        :param exp_frac_bits:   Fraction bits of the exp table, default
                                total_bits + frac_bits
        :param recip_addr_bits: Address bits of the reciprocal table, default
                                frac_bits + 2
        """
        super().__init__()
        self._config = FxpArithmetic(
            FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=True)
        )
        if exp_frac_bits is None:
            exp_frac_bits = total_bits + frac_bits
        if recip_addr_bits is None:
            recip_addr_bits = frac_bits + 2
        if not 0 <= exp_frac_bits < MAX_BITS:
            raise ValueError(f"exp_frac_bits has to be between 0 and {MAX_BITS - 1}")
        if not 1 <= recip_addr_bits <= 12:
            raise ValueError("recip_addr_bits has to be between 1 and 12")
        recip_frac_bits = frac_bits + 4
        if recip_frac_bits >= MAX_BITS:
            raise ValueError(f"frac_bits has to be at most {MAX_BITS - 5}")
        self.in_features: int | None = None
        self.num_rows = num_rows
        self.bits_exp = exp_frac_bits + 1
        self.bits_recip = recip_frac_bits + 1
        self.recip_addr = recip_addr_bits
        self.shift = recip_frac_bits - frac_bits
        self.lut_exp = exp_table(total_bits, frac_bits, exp_frac_bits)
        self.lut_recip = recip_table(recip_addr_bits, 2**recip_frac_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Fixed-point inputs of the shape (..., in_features)
        :return:  Fixed-point outputs of the same shape
        """
        if x.dim() == 0:
            raise ValueError("Expected inputs with at least one dimension")
        self.in_features = x.shape[-1]
        step = self._config.config.minimum_step_as_rational
        q = torch.clamp(
            torch.round(x.detach().double() / step),
            self._config.minimum_as_integer,
            self._config.maximum_as_integer,
        ).long()
        distance = q.amax(dim=-1, keepdim=True) - q
        index = distance.clamp(max=len(self.lut_exp))
        exp_val = torch.tensor(self.lut_exp + [0], device=x.device)[index]
        total = exp_val.sum(dim=-1, keepdim=True)
        lead = torch.zeros_like(total)
        for bit in range(1, int(total.max()).bit_length()):
            lead += (total >= 2**bit).long()
        size = 2**self.recip_addr
        address = torch.bitwise_right_shift(total * size, lead) - size
        recip = torch.tensor(self.lut_recip, device=x.device)[address]
        y = torch.bitwise_right_shift(exp_val * recip, self.shift + lead)
        y = y.clamp(max=self._config.maximum_as_integer)
        return (y.double() * step).to(x.dtype)

    def create_design(self, name: str) -> SoftmaxDesign:
        if self.in_features is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        return SoftmaxDesign(
            name=name,
            total_bits=self._config.total_bits,
            in_features=self.in_features,
            num_rows=self.num_rows,
            bits_exp=self.bits_exp,
            bits_recip=self.bits_recip,
            recip_addr=self.recip_addr,
            shift=self.shift,
            lut_exp=self.lut_exp,
            lut_recip=self.lut_recip,
        )
