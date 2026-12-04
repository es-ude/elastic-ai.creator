import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CONTROL_PORTS = (
    "CLK_SYS",
    "RSTN",
    "EN",
    "DO_CALC",
    "MOD_RDY",
    "NEXT_RDY",
    "DATA_IN",
    "DATA_OUT",
    "DATA_VALID",
)

_EXPOSED_PARAMETERS = ("NUM_MULT",)
_NETWORK_OUTPUTS = ("DATA_OUT", "DATA_VALID", "MOD_RDY")


@dataclass(frozen=True)
class VerilogPort:
    direction: str
    name: str
    msb: str


@dataclass(frozen=True)
class VerilogModule:
    """Name, parameters with their default values and ports of a module."""

    name: str
    parameters: dict[str, int]
    ports: dict[str, VerilogPort]

    @property
    def is_clocked(self) -> bool:
        return "DO_CALC" in self.ports and "DATA_IN" in self.ports

    @property
    def is_combinational(self) -> bool:
        return "A" in self.ports and "Q" in self.ports

    def width(self, port: str, overrides: dict[str, int] | None = None) -> int:
        msb = self.ports[port].msb
        if msb == "":
            return 1
        return evaluate(msb, self.parameters | (overrides or {})) + 1


def _clog2(value: int) -> int:
    return 0 if value <= 1 else math.ceil(math.log2(value))


def evaluate(expression: str, parameters: dict[str, int]) -> int:
    """Value of a constant Verilog expression with integer parameters."""
    python = re.sub(r"\d*'s?[dD](\d+)", r"\1", expression)
    python = python.replace("$clog2", "_clog2").replace("/", "//")
    return int(eval(python, {"__builtins__": {}, "_clog2": _clog2}, parameters))


def parse_modules(code: str) -> list[VerilogModule]:
    modules = []
    pattern = r"^\s*module\s+(\w+)\s*(?:#\s*\((.*?)\)\s*)?\((.*?)\)\s*;"
    for match in re.finditer(pattern, code, re.MULTILINE | re.DOTALL):
        name, header, port_list = match.groups()
        header = header or ""
        parameters: dict[str, int] = {}
        for parameter, value in re.findall(
            r"parameter\s+(?:integer\s+)?(\w+)\s*=\s*([^,\n]+?)\s*(?:,|$)",
            header,
            re.MULTILINE,
        ):
            try:
                parameters[parameter] = evaluate(value, parameters)
            except (NameError, SyntaxError, TypeError, ValueError):
                continue
        ports = {
            port: VerilogPort(direction, port, msb.strip())
            for direction, msb, port in re.findall(
                r"(input|output)\s+(?:wire|reg)?\s*(?:signed)?\s*"
                r"(?:\[\s*(.+?)\s*:\s*0\s*\])?\s*(\w+)",
                port_list,
            )
        }
        modules.append(VerilogModule(name, parameters, ports))
    return modules


def find_top_module(folder: Path) -> VerilogModule:
    """The module of a layer folder which no other module there instantiates."""
    defined: dict[str, VerilogModule] = {}
    instantiated: set[str] = set()
    for file in sorted(folder.glob("*.v")):
        code = file.read_text()
        for module in parse_modules(code):
            defined[module.name] = module
        instantiated.update(
            re.findall(r"^\s*(\w+)\s*(?:#\s*\(|\w+\s*\()", code, re.MULTILINE)
        )
    tops = [module for name, module in defined.items() if name not in instantiated]
    if len(tops) != 1:
        raise ValueError(f"No unique top module in {folder}: {[t.name for t in tops]}")
    return tops[0]


@dataclass(frozen=True)
class VerilogLayer:
    """Instance of a layer module in the network with its parameter overrides."""

    instance: str
    module: VerilogModule
    overrides: dict[str, int]

    @property
    def input_port(self) -> str:
        return "DATA_IN" if self.module.is_clocked else "A"

    @property
    def output_port(self) -> str:
        return "DATA_OUT" if self.module.is_clocked else "Q"

    @property
    def parameters(self) -> dict[str, int]:
        """Parameters set in the instance: the exposed ones and the overrides."""
        exposed = {
            name: self.module.parameters[name]
            for name in _EXPOSED_PARAMETERS
            if name in self.module.parameters
        }
        return exposed | self.overrides

    def signal(self, port: str) -> str:
        return f"{self.instance}_{port}"

    def width(self, port: str) -> int:
        return self.module.width(port, self.overrides)


def plan_layers(
    modules: list[tuple[str, VerilogModule]], width_in: int
) -> list[VerilogLayer]:
    """Checks that the data widths of neighbouring layers fit.

    Combinational layers get NUM_INPUTS from the width of the layer before,
    if they have the parameters NUM_INPUTS and BITWIDTH_IN.
    """
    layers: list[VerilogLayer] = []
    width = width_in
    for instance, module in modules:
        if not (module.is_clocked or module.is_combinational):
            raise NotImplementedError(
                f"{module.name} has neither DO_CALC and DATA_IN nor the ports A and Q"
            )
        missing = [p for p in _CONTROL_PORTS if p not in module.ports]
        if module.is_clocked and missing:
            raise NotImplementedError(f"{module.name} has no port {missing}")
        overrides: dict[str, int] = {}
        layer = VerilogLayer(instance, module, overrides)
        adjustable = {"NUM_INPUTS", "BITWIDTH_IN"} <= module.parameters.keys()
        if module.is_combinational and adjustable and layer.width("A") != width:
            num_inputs, rest = divmod(width, module.parameters["BITWIDTH_IN"])
            if rest == 0:
                overrides["NUM_INPUTS"] = num_inputs
        if layer.width(layer.input_port) != width:
            raise ValueError(
                f"{instance}: {layer.input_port} has {layer.width(layer.input_port)} "
                f"bits, but the layer before provides {width} bits"
            )
        width = layer.width(layer.output_port)
        layers.append(layer)
    return layers


def create_nets(layers: list[VerilogLayer]) -> dict[str, str]:
    """Net of each port of each layer, keyed by instance_port.

    Ports which are connected share one net. It is named after the output port
    that drives it, or after the output of the network, or after the input of
    the network. Unused inputs are tied to 'd0.
    """
    connections = create_connections(layers)
    nets: dict[str, str] = {}
    for layer in layers:
        for port in layer.module.ports.values():
            if port.direction == "output":
                nets[layer.signal(port.name)] = layer.signal(port.name)
    for output in _NETWORK_OUTPUTS:
        if connections[output] in nets:
            nets[connections[output]] = output
    for destination, source in connections.items():
        if destination not in _NETWORK_OUTPUTS:
            nets[destination] = nets.get(source, source)
    return nets


def create_signal_definitions(layers: list[VerilogLayer]) -> list[str]:
    """One wire for each net between the layers."""
    nets = create_nets(layers)
    definitions = set()
    for layer in layers:
        for port in layer.module.ports.values():
            net = nets[layer.signal(port.name)]
            if port.direction == "output" and net not in _NETWORK_OUTPUTS:
                width = layer.width(port.name)
                bits = f"[{width - 1}:0] " if width > 1 else ""
                definitions.add(f"wire {bits}{net};")
    return sorted(definitions)


def create_instantiations(layers: list[VerilogLayer]) -> list[str]:
    """Lines of the instances, each parameter and each port in its own line."""
    nets = create_nets(layers)
    lines: list[str] = []
    for layer in layers:
        if layer.parameters:
            lines.append(f"{layer.module.name} #(")
            lines += _list_items(f".{k}({v})" for k, v in layer.parameters.items())
            lines.append(f") {layer.instance} (")
        else:
            lines.append(f"{layer.module.name} {layer.instance} (")
        lines += _list_items(
            f".{port}({nets[layer.signal(port)]})" for port in layer.module.ports
        )
        lines.append(");")
    return lines


def _list_items(items: Iterable[str]) -> list[str]:
    entries = list(items)
    last = len(entries) - 1
    return [f"    {entry}{'' if i == last else ','}" for i, entry in enumerate(entries)]


def create_assignments(layers: list[VerilogLayer]) -> list[str]:
    """Outputs of the network which are driven by an input of the network."""
    nets = create_nets(layers)
    return [
        f"assign {output} = {source};"
        for output, source in sorted(create_connections(layers).items())
        if output in _NETWORK_OUTPUTS and source not in nets
    ]


def create_connections(layers: list[VerilogLayer]) -> dict[str, str]:
    """Destination and source of each connection inside the network.

    Data and DATA_VALID run from each layer to the next one, combinational
    layers only pass the data. MOD_RDY of each clocked layer goes to NEXT_RDY of
    the clocked layer before it, NEXT_RDY of the network goes to the last one.
    Further inputs of the layers are tied to zero.
    """
    connections: dict[str, str] = {}
    data, valid = "DATA_IN", "DO_CALC"
    clocked: list[VerilogLayer] = []
    for layer in layers:
        connections[layer.signal(layer.input_port)] = data
        data = layer.signal(layer.output_port)
        if not layer.module.is_clocked:
            continue
        for name in ("CLK_SYS", "RSTN", "EN"):
            connections[layer.signal(name)] = name
        connections[layer.signal("DO_CALC")] = valid
        valid = layer.signal("DATA_VALID")
        for port in layer.module.ports.values():
            if port.direction == "input" and port.name not in _CONTROL_PORTS:
                connections[layer.signal(port.name)] = "'d0"
        clocked.append(layer)

    for layer, following in zip(clocked, clocked[1:], strict=False):
        connections[layer.signal("NEXT_RDY")] = following.signal("MOD_RDY")
    if clocked:
        connections[clocked[-1].signal("NEXT_RDY")] = "NEXT_RDY"
    connections["DATA_OUT"] = data
    connections["DATA_VALID"] = valid
    connections["MOD_RDY"] = clocked[0].signal("MOD_RDY") if clocked else "NEXT_RDY"
    return connections
