from contextlib import ExitStack
from typing import Any, Optional, Protocol

import torch

from .lstm_cell import LSTMCell


class LayerFactory(Protocol):
    def lstm(self, input_size: int, hidden_size: int, bias: bool) -> LSTMCell: ...


class LSTM(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        proj_size: int = 0,
        device: Any = None,
        dtype: Any = None,
        *,
        layers: LayerFactory,
    ) -> None:
        """LSTM over a sequence, built from the cells of a factory

        The arguments are those of torch.nn.LSTM. The cell of the first layer is
        stored as `cell`, the cells of the further layers in `upper_cells`.
        `bidirectional` and `proj_size` are not supported yet.

        :param layers:  Creates the cell of each layer
        """
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers has to be at least 1")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout has to be between 0 and 1")
        if bidirectional:
            raise NotImplementedError("bidirectional LSTMs are not supported")
        if proj_size != 0:
            raise NotImplementedError("proj_size is not supported")
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.proj_size = proj_size
        self.cell = layers.lstm(
            input_size=input_size, hidden_size=hidden_size, bias=bias
        )
        self.upper_cells = torch.nn.ModuleList(
            layers.lstm(input_size=hidden_size, hidden_size=hidden_size, bias=bias)
            for _ in range(num_layers - 1)
        )
        if device is not None or dtype is not None:
            self.to(device=device, dtype=dtype)

    @property
    def cells(self) -> list[torch.nn.Module]:
        return [self.cell, *self.upper_cells]

    @property
    def hidden_size(self) -> int:
        return self.cell.hidden_size

    @property
    def input_size(self) -> int:
        return self.cell.input_size

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        :param x:       Inputs of the shape (sequence, [batch,] input_size), the
                        first two dimensions are swapped if batch_first
        :param state:   Initial states of the shape (num_layers, [batch,] hidden_size)
        :return:        The outputs of the last layer and the final states
        """
        batched = x.dim() == 3

        if batched and self.batch_first:
            x = x.transpose(0, 1)

        initial_h = None if state is None else state[0].unbind(0)
        initial_c = None if state is None else state[1].unbind(0)

        steps = list(torch.unbind(x, dim=0))
        if len(steps) == 0:
            raise RuntimeError("Number of samples must be larger than 0.")

        final_h, final_c = [], []
        with ExitStack() as stack:
            for cell in self.cells:
                if isinstance(cell, LSTMCell):
                    stack.enter_context(cell.cached_params())

            for layer, cell in enumerate(self.cells):
                layer_state = (
                    None
                    if initial_h is None or initial_c is None
                    else (initial_h[layer], initial_c[layer])
                )
                outputs = []
                for step in steps:
                    hidden_state, cell_state = cell(step, layer_state)
                    layer_state = (hidden_state, cell_state)
                    outputs.append(hidden_state)
                final_h.append(hidden_state)
                final_c.append(cell_state)
                steps = outputs
                if self.training and self.dropout > 0.0 and layer < self.num_layers - 1:
                    steps = [
                        torch.nn.functional.dropout(output, p=self.dropout)
                        for output in steps
                    ]

        result = torch.stack(steps, dim=1 if batched and self.batch_first else 0)
        return result, (torch.stack(final_h), torch.stack(final_c))
