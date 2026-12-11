import torch


class SiLU(torch.nn.SiLU):
    def __init__(self, inplace: bool = False) -> None:
        super().__init__(inplace=inplace)
