from collections.abc import Iterator
from typing import Any, cast

import torch

from elasticai.creator.nn.design_creator_module import DesignCreatorModule
from elasticai.creator.vhdl.design.design import Design

from .design import Sequential as _SequentialDesign
from .engine import create_engine_design


class Sequential(DesignCreatorModule, torch.nn.Sequential):
    def __init__(self, *submodules: DesignCreatorModule):
        super().__init__(*cast(tuple[torch.nn.Module, ...], submodules))

    def create_sequential_design(
        self, sub_designs: list[Design], name: str
    ) -> _SequentialDesign:
        return _SequentialDesign(sub_designs=sub_designs, name=name)

    def create_design(self, name: str) -> _SequentialDesign:
        """Design with one module for each layer, connected in the order of the layers.

        The Verilog export writes each layer into its own subfolder and a top
        module which wires them. create_engine computes all layers on one engine
        instead.

        :param name:    Name of the design, in Verilog the name of the top module
        """
        return self._create_design_with_counters(name, name_counters={})

    def create_engine(self, name: str, engine: str = "mlp", **options: Any) -> Design:
        """Design which computes all layers on one engine, not one module for each.

        :param name:    Name of the design
        :param engine:  Kind of engine, "mlp" is the MLP engine with one MAC unit
                        for all layers (see ENGINES in engine.py)
        :param options: Options of the engine, e.g. num_mult, use_bram and use_lut_mult
                        of the MLP engine
        """
        return create_engine_design(self, name, engine, **options)

    def _create_design_with_counters(
        self, name: str, name_counters: dict[str, int]
    ) -> _SequentialDesign:
        registry = _Registry(name_counters)
        submodules: list[DesignCreatorModule] = [
            cast(DesignCreatorModule, m) for m in self.children()
        ]
        for module in submodules:
            registry.register(module.__class__.__name__.lower(), module)
        subdesigns = list(registry.build_designs())
        return self.create_sequential_design(sub_designs=subdesigns, name=name)


class _Registry:
    def __init__(self, name_counters: dict[str, int]) -> None:
        self._nodes: dict[str, DesignCreatorModule] = {}
        self._name_counters = name_counters

    def _make_name_unique(self, name: str) -> str:
        return f"{name}_{self._get_counter_for_name(name)}"

    def _get_counter_for_name(self, name: str) -> int:
        if name in self._name_counters:
            return self._name_counters[name]
        else:
            return 0

    def _increment_name_counter(self, name: str):
        self._name_counters[name] = 1 + self._get_counter_for_name(name)

    def register(self, name: str, d: DesignCreatorModule):
        unique_name = self._make_name_unique(name)
        self._nodes[unique_name] = d
        self._increment_name_counter(name)

    def build_designs(self) -> Iterator[Design]:
        for name, module in self._nodes.items():
            if isinstance(module, Sequential):
                yield module._create_design_with_counters(name, self._name_counters)
            else:
                yield module.create_design(name)
