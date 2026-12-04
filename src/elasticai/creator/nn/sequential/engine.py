from importlib import import_module
from typing import Any

import torch

from elasticai.creator.vhdl.design.design import Design

ENGINES = {
    "mlp": "elasticai.creator_plugins.mlp_engine.design",
}


def create_engine_design(
    sequential: torch.nn.Sequential, name: str, engine: str, **options: Any
) -> Design:
    """Design which computes the whole Sequential on one engine.

    The engine is one of ENGINES. Its module provides create_design(sequential,
    name, **options) for the options of the engine. Importing it only when it is
    used keeps the plugins independent of the layers.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine has to be one of {tuple(ENGINES)}, got {engine!r}")
    module = import_module(ENGINES[engine])
    return module.create_design(sequential, name, **options)
