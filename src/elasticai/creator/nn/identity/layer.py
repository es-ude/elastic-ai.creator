from torch import Tensor

from elasticai.creator.base_modules.identity import Identity
from elasticai.creator.nn.design_creator_module import DesignCreatorModule

from .design import BufferedIdentity as IdentityDesign
from .design import BufferlessDesign


def _num_values(x: Tensor) -> int:
    return x.numel() // x.shape[0] if x.dim() > 1 else x.numel()


class BufferedIdentity(DesignCreatorModule, Identity):
    def __init__(self, total_bits: int, num_input_features: int | None = None) -> None:
        """Passes the values on and offers the address interface of the buffers

        :param total_bits:          Total number of bits
        :param num_input_features:  Number of values per sample, default: taken
                                    from the last forward pass
        """
        super().__init__()
        self._num_input_bits = total_bits
        self._num_input_features = num_input_features
        self._size_given = num_input_features is not None

    def forward(self, input: Tensor) -> Tensor:
        if not self._size_given:
            self._num_input_features = _num_values(input)
        return super().forward(input)

    def create_design(self, name: str) -> IdentityDesign:
        if self._num_input_features is None:
            raise RuntimeError(
                "The size of the inputs is unknown, run one forward pass first"
            )
        return IdentityDesign(
            name=name,
            num_input_features=self._num_input_features,
            num_input_bits=self._num_input_bits,
        )


class BufferlessIdentity(DesignCreatorModule, Identity):
    def __init__(self, total_bits: int, num_input_features: int | None = None) -> None:
        """Passes the values on without a buffer interface

        :param total_bits:          Total number of bits
        :param num_input_features:  Number of values per sample, default: taken
                                    from the last forward pass
        """
        super().__init__()
        self._num_input_bits = total_bits
        self._num_input_features = num_input_features
        self._size_given = num_input_features is not None

    def forward(self, input: Tensor) -> Tensor:
        if not self._size_given:
            self._num_input_features = _num_values(input)
        return super().forward(input)

    def create_design(self, name: str) -> BufferlessDesign:
        return BufferlessDesign(
            name=name,
            num_input_bits=self._num_input_bits,
            num_input_features=self._num_input_features,
        )
