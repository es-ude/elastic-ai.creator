import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

_CONTROL_PORTS = (
    "CLK_SYS",
    "RSTN",
    "EN",
    "DO_CALC",
    "MOD_RDY",
    "NEXT_RDY",
    "DATA_OUT",
    "DATA_VALID",
)
_INPUT_PORTS = ("VEC_IN", "DATA_IN")

_EXPOSED_PARAMETERS = ("NUM_MULT",)
_NETWORK_OUTPUTS = ("DATA_OUT", "DATA_VALID", "MOD_RDY", "ADR_IN")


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
    def reads_by_address(self) -> bool:
        return "ADR_IN" in self.ports and "DATA_IN" in self.ports

    @property
    def read_parameter(self) -> str:
        """Parameter with the number of words which are read per cycle (NUM_READ_OUT for a network)."""
        return "NUM_READ_OUT" if "NUM_READ_OUT" in self.parameters else "NUM_RD"

    @property
    def provides_read_port(self) -> bool:
        return "ADR_OUT" in self.ports and self.read_parameter in self.parameters

    @property
    def lanes(self) -> int:
        """Number of values which a layer reads by address in each cycle."""
        return self.parameters.get("NUM_MULT", self.parameters.get("NUM_READ_IN", 1))

    def result_count(self, overrides: dict[str, int] | None = None) -> int:
        """Number of results of a layer which provides a read port."""
        parameters = self.parameters | (overrides or {})
        if "SIZE_OUTPUT" in parameters:
            return parameters["SIZE_OUTPUT"]
        if "NUM_ROWS" in parameters:
            return parameters["NUM_ROWS"] * parameters["NUM_INPUTS"]
        if "CH_OUT" in parameters:
            length = (
                parameters["LENGTH"] - parameters.get("KERNEL_SIZE", 1)
            ) // parameters.get("STRIDE", 1) + 1
            if parameters.get("POOL_MODE", 0) != 0:
                length = (length - parameters["POOL_SIZE"]) // parameters[
                    "POOL_STEP"
                ] + 1
            return parameters["CH_OUT"] * length
        if "NUM_CHANNELS" in parameters and "KERNEL_SIZE" in parameters:
            length = (
                parameters["NUM_INPUTS"] - parameters["KERNEL_SIZE"]
            ) // parameters["STRIDE"] + 1
            return parameters["NUM_CHANNELS"] * length
        return 1

    @property
    def is_clocked(self) -> bool:
        return "DO_CALC" in self.ports and (
            "VEC_IN" in self.ports or self.reads_by_address
        )

    @property
    def input_size(self) -> int:
        """Number of input values of a layer which reads them by address."""
        if "SIZE_INPUT" in self.parameters:
            return self.parameters["SIZE_INPUT"]
        if "CH_IN" in self.parameters:
            return self.parameters["CH_IN"] * self.parameters["LENGTH"]
        if "NUM_ROWS" in self.parameters:
            return self.parameters["NUM_ROWS"] * self.parameters["NUM_INPUTS"]
        return self.parameters["NUM_CHANNELS"] * self.parameters["NUM_INPUTS"]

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


def _ternary(expression: str) -> str:
    """Python form of the conditional operator (cond ? a : b) of Verilog."""
    depth, question, colon, nested = 0, -1, -1, 0
    for index, char in enumerate(expression):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif depth == 0 and char == "?":
            if question < 0:
                question = index
            else:
                nested += 1
        elif depth == 0 and char == ":" and question >= 0:
            if nested:
                nested -= 1
            else:
                colon = index
                break
    if question >= 0 and colon >= 0:
        cond = _ternary(expression[:question])
        first = _ternary(expression[question + 1 : colon])
        second = _ternary(expression[colon + 1 :])
        return f"(({first}) if ({cond}) else ({second}))"
    result, index = "", 0
    while index < len(expression):
        if expression[index] != "(":
            result += expression[index]
            index += 1
            continue
        depth, end = 0, index
        while True:
            depth += (expression[end] == "(") - (expression[end] == ")")
            if depth == 0:
                break
            end += 1
        result += "(" + _ternary(expression[index + 1 : end]) + ")"
        index = end + 1
    return result


def evaluate(expression: str, parameters: dict[str, int]) -> int:
    """Value of a constant Verilog expression with integer parameters."""
    python = re.sub(r"\d*'s?[dD](\d+)", r"\1", expression)
    python = python.replace("$clog2", "_clog2").replace("/", "//")
    python = _ternary(python)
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


@dataclass
class VerilogLayer:
    """Instance of a layer module in the network with its parameter overrides.

    A layer which reads its inputs by address (ADR_IN, DATA_IN) gets them directly
    from the result registers of the layer before (direct), if that layer has a
    read port (ADR_OUT, DATA_OUT) and only layers without clock which treat each
    value on its own (activation, flatten) are in between (lane_wise). Otherwise
    the layer before provides all results as one vector (serves_vector): NUM_RD is
    the number of results and the addresses 0 ... N-1 are fixed. The top module
    reads this vector with a multiplexer, or it goes to a layer without clock.

    The output of the network is read by address like the input of a layer: ADR_OUT
    and DATA_OUT of the network have NUM_READ_OUT words. If the last layer with a read
    port is followed only by layers without clock which treat each value on its own,
    it is connected directly (output_direct, set at the last layer of the network, the
    parameter NUM_READ_OUT of the top module goes to NUM_RD). Otherwise the top module
    reads the vector of the last layer with a multiplexer.

    If the first layer of the network reads by address, the network reads its inputs
    from outside the same way (address_input): ADR_IN and DATA_IN of the layer are the
    ports ADR_IN and DATA_IN of the network, with the lanes of the layer as NUM_READ_IN
    (the parameter NUM_READ_IN of the top module goes to the lane parameter of the first layer).
    So a network is a layer with the same ports. Otherwise the network gets the vector VEC_IN.
    """

    instance: str
    module: VerilogModule
    overrides: dict[str, int]
    direct: bool = False
    lane_wise: bool = False
    serves_vector: bool = False
    output_direct: bool = False
    address_input: bool = False
    expressions: dict[str, str] = field(default_factory=dict)

    @property
    def input_port(self) -> str:
        if self.module.reads_by_address:
            return "DATA_IN"
        return "VEC_IN" if self.module.is_clocked else "A"

    @property
    def output_port(self) -> str:
        return "DATA_OUT" if self.module.is_clocked else "Q"

    @property
    def vector_width(self) -> int:
        """Bits of all results of the layer, as vector with element 0 at the LSB."""
        if self.module.provides_read_port:
            word = self.module.width("DATA_OUT", {self.module.read_parameter: 1})
            return self.module.result_count(self.overrides) * word
        return self.width(self.output_port)

    @property
    def address_bits(self) -> int:
        """Bits of one address of the read port of the layer."""
        return self.module.width("ADR_OUT", {self.module.read_parameter: 1})

    @property
    def parameters(self) -> dict[str, int | str]:
        """Parameters set in the instance: the exposed ones and the overrides.

        A parameter which is given by an expression of the parameters of the top
        module (NUM_READ_IN, NUM_READ_OUT) has the expression as value.
        """
        exposed = {
            name: self.module.parameters[name]
            for name in _EXPOSED_PARAMETERS
            if name in self.module.parameters
        }
        values: dict[str, int | str] = dict(exposed | self.overrides)
        values.update(self.expressions)
        return values

    def signal(self, port: str) -> str:
        return f"{self.instance}_{port}"

    def width(self, port: str) -> int:
        return self.module.width(port, self.overrides)


def plan_layers(
    modules: list[tuple[str, VerilogModule]],
    width_in: int,
    num_read: int = 1,
) -> list[VerilogLayer]:
    """Checks that the data widths of neighbouring layers fit.

    Combinational layers get NUM_INPUTS from the width of the layer before,
    if they have the parameters NUM_INPUTS and BITWIDTH_IN. A layer which reads
    its inputs by address is connected directly to the read port of the layer
    before, if possible (see VerilogLayer). Then the layer before gets NUM_RD
    from the multipliers of the layer and the combinational layers in between
    work on NUM_MULT values. The output of the network is read like this with
    num_read words (the parameter NUM_READ_OUT of the top module). If the first
    layer reads by address, its ports become the read port of the network, see
    VerilogLayer.

    :param modules:     Instance names and modules of the layers
    :param width_in:    Bits of all inputs of the network
    :param num_read:    Number of words which are read from the output
    :return:            The layers with their connections
    """
    layers: list[VerilogLayer] = []
    width = width_in
    producer: VerilogLayer | None = None
    segment: list[VerilogLayer] = []
    for instance, module in modules:
        if not (module.is_clocked or module.is_combinational):
            raise NotImplementedError(
                f"{module.name} has neither DO_CALC and VEC_IN/DATA_IN nor the "
                "ports A and Q"
            )
        missing = [p for p in _CONTROL_PORTS if p not in module.ports]
        if module.is_clocked and missing:
            raise NotImplementedError(f"{module.name} has no port {missing}")
        overrides: dict[str, int] = {}
        layer = VerilogLayer(instance, module, overrides)
        if module.is_clocked and "NUM_MULT" in module.parameters:
            layer.expressions["NUM_MULT"] = multiplier_parameter(instance)
        adjustable = {"NUM_INPUTS", "BITWIDTH_IN"} <= module.parameters.keys()
        if module.is_combinational and adjustable and layer.width("A") != width:
            num_inputs, rest = divmod(width, module.parameters["BITWIDTH_IN"])
            if rest == 0:
                overrides["NUM_INPUTS"] = num_inputs
        if module.reads_by_address:
            lanes = module.lanes
            expected = module.input_size * (layer.width("DATA_IN") // lanes)
            if expected != width:
                raise ValueError(
                    f"{instance}: the {module.input_size} inputs have {expected} "
                    f"bits, but the layer before provides {width} bits"
                )
            if not layers and module.reads_by_address:
                _check_address_input(layer)
                layer.address_input = True
                lane_parameter = (
                    "NUM_MULT" if "NUM_MULT" in module.parameters else "NUM_READ_IN"
                )
                layer.expressions[lane_parameter] = "NUM_READ_IN"
            if producer is not None and _fits_directly(producer, segment, layer):
                layer.direct = True
                producer.overrides[producer.module.read_parameter] = lanes
                lane_expression = layer.expressions.get("NUM_MULT")
                if lane_expression is not None:
                    producer.expressions[producer.module.read_parameter] = (
                        lane_expression
                    )
                for passive in segment:
                    passive.lane_wise = True
                    passive.overrides.update(_lane_overrides(passive.module, lanes))
                    if lane_expression is not None:
                        passive.expressions["NUM_INPUTS"] = lane_expression
        elif layer.width(layer.input_port) != width:
            raise ValueError(
                f"{instance}: {layer.input_port} has {layer.width(layer.input_port)} "
                f"bits, but the layer before provides {width} bits"
            )
        width = layer.vector_width
        layers.append(layer)
        if module.is_clocked:
            producer = layer if module.provides_read_port else None
            segment = []
        else:
            segment.append(layer)
    if (
        layers
        and producer is not None
        and producer.module.read_parameter not in producer.overrides
    ):
        if _lane_width(producer, segment, num_read) is not None:
            layers[-1].output_direct = True
            producer.overrides[producer.module.read_parameter] = num_read
            producer.expressions[producer.module.read_parameter] = "NUM_READ_OUT"
            for passive in segment:
                passive.lane_wise = True
                passive.overrides.update(_lane_overrides(passive.module, num_read))
                passive.expressions["NUM_INPUTS"] = "NUM_READ_OUT"
    for layer in layers:
        read_parameter = layer.module.read_parameter
        if layer.module.provides_read_port and read_parameter not in layer.overrides:
            layer.overrides[read_parameter] = layer.module.result_count(layer.overrides)
            layer.serves_vector = True
    return layers


def multiplier_parameter(instance: str) -> str:
    """Name of the localparam of the top module with the number of multipliers of a layer."""
    return f"NUM_MULT_{instance.upper()}"


def create_multiplier_parameters(layers: list[VerilogLayer]) -> list[str]:
    """Localparams with the number of multipliers of the layers.

    A layer which reads the inputs of the network gets NUM_READ_IN instead. The layer
    before a layer, and the layers without clock in between, work on the same number
    of lanes. A weight memory is packed for the number of multipliers it was
    generated for, so a changed value needs new weights.
    """
    return [
        f"localparam integer {expression} = {layer.module.parameters['NUM_MULT']};"
        for layer in layers
        if (expression := layer.expressions.get("NUM_MULT"))
        == multiplier_parameter(layer.instance)
    ]


def _check_address_input(layer: VerilogLayer) -> None:
    lanes = layer.module.lanes
    if layer.width("ADR_IN") != lanes * layer.module.input_size.bit_length():
        raise ValueError(
            f"{layer.instance}: ADR_IN has {layer.width('ADR_IN')} bits, expected "
            f"{lanes} addresses of $clog2(SIZE_INPUT + 1) bits"
        )


def input_ports(layers: list[VerilogLayer]) -> tuple[str, str]:
    """Parameter and ports of the network for its input values.

    :return: Parameter line (empty if not used) and the declaration of the ports for the input values
    """
    if layers and layers[0].address_input:
        return (
            f",\n    parameter integer NUM_READ_IN = {layers[0].module.lanes}",
            "output wire [NUM_READ_IN*$clog2(SIZE_INPUT + 1)-1:0] ADR_IN,\n"
            "    input wire signed [NUM_READ_IN* BITWIDTH_IN-1:0] DATA_IN,",
        )
    return "", "input wire signed [SIZE_INPUT* BITWIDTH_IN-1:0] VEC_IN,"


def output_width(layers: list[VerilogLayer]) -> int:
    """Bits of all results of the network, as vector with element 0 at the LSB."""
    if layers[-1].output_direct:
        return [layer for layer in layers if layer.module.is_clocked][-1].vector_width
    return layers[-1].vector_width


def _lane_overrides(module: VerilogModule, lanes: int) -> dict[str, int]:
    overrides = {"NUM_INPUTS": lanes}
    if "NUM_CHANNELS" in module.parameters:
        overrides["NUM_CHANNELS"] = 1
    return overrides


def _lane_width(
    producer: VerilogLayer, segment: list[VerilogLayer], lanes: int
) -> int | None:
    """Bits of the words which are read from the producer through the layers
    without clock, None if these cannot work on one word each."""
    width = producer.module.width("DATA_OUT", {producer.module.read_parameter: lanes})
    for passive in segment:
        overrides = passive.overrides | _lane_overrides(passive.module, lanes)
        if (
            "NUM_INPUTS" not in passive.module.parameters
            or "BITWIDTH_IN" not in passive.module.parameters
            or passive.width("A") != passive.width("Q")
            or passive.module.width("A", overrides) != width
        ):
            return None
        width = passive.module.width("Q", overrides)
    return width


def _fits_directly(
    producer: VerilogLayer, segment: list[VerilogLayer], consumer: VerilogLayer
) -> bool:
    """True if the consumer can read the results of the producer lane by lane."""
    lanes = consumer.module.lanes
    read_parameter = producer.module.read_parameter
    if read_parameter not in producer.module.parameters:
        return False
    if producer.module.width("ADR_OUT", {read_parameter: lanes}) != consumer.width(
        "ADR_IN"
    ):
        return False
    return _lane_width(producer, segment, lanes) == consumer.width("DATA_IN")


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
        if connections.get(output) in nets:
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
        if (
            layer.module.reads_by_address
            and not layer.direct
            and not layer.address_input
        ):
            width = layer.width("DATA_IN")
            definitions.add(f"wire [{width - 1}:0] {layer.signal('DATA_IN')};")
        if layer.serves_vector:
            width = layer.width("ADR_OUT")
            definitions.add(f"wire [{width - 1}:0] {layer.signal('ADR_OUT')};")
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
    """Outputs of the network which are driven by an input of the network, and
    the multiplexers which read the vector of the layer before by address."""
    nets = create_nets(layers)
    assignments = [
        f"assign {output} = {source};"
        for output, source in sorted(create_connections(layers).items())
        if output in _NETWORK_OUTPUTS and source not in nets
    ]
    if not layers[-1].output_direct:
        assignments += _output_multiplexer(layers[-1])
    for layer in layers:
        if layer.serves_vector:
            bits = layer.address_bits
            count = layer.module.result_count(layer.overrides)
            loop = f"g_{layer.instance}_adr"
            assignments += [
                f"genvar {loop}_k;",
                "generate",
                f"    for ({loop}_k = 0; {loop}_k < {count}; {loop}_k = {loop}_k + 1) begin : {loop}",
                f"        assign {layer.signal('ADR_OUT')}[{loop}_k * {bits} +: {bits}] = {loop}_k;",
                "    end",
                "endgenerate",
            ]
    sources = _vector_sources(layers)
    for layer in layers:
        if not layer.module.reads_by_address or layer.direct or layer.address_input:
            continue
        lanes = layer.module.lanes
        bits_value = layer.width("DATA_IN") // lanes
        bits_adr = layer.width("ADR_IN") // lanes
        vector = nets.get(sources[layer.instance], sources[layer.instance])
        for lane in range(lanes):
            address = f"{layer.signal('ADR_IN')}[{lane * bits_adr} +: {bits_adr}]"
            assignments.append(
                f"assign {layer.signal('DATA_IN')}[{lane * bits_value} +: {bits_value}]"
                f" = {vector}[{address} * {bits_value} +: {bits_value}];"
            )
    return assignments


def _output_multiplexer(last: VerilogLayer) -> list[str]:
    """DATA_OUT of the network reads the vector of the last layer with ADR_OUT."""
    vector = last.signal(last.output_port)
    return [
        "genvar g_data_out;",
        "generate",
        "    for (g_data_out = 0; g_data_out < NUM_READ_OUT; g_data_out = g_data_out + 1) begin : g_data_out_rd",
        "        assign DATA_OUT[g_data_out * BITWIDTH_OUT +: BITWIDTH_OUT] = "
        f"{vector}[ADR_OUT[g_data_out * $clog2(SIZE_OUTPUT + 1) +: $clog2(SIZE_OUTPUT + 1)] "
        "* BITWIDTH_OUT +: BITWIDTH_OUT];",
        "    end",
        "endgenerate",
    ]


def _vector_sources(layers: list[VerilogLayer]) -> dict[str, str]:
    """Vector which each layer gets as input, keyed by instance."""
    sources: dict[str, str] = {}
    data = "VEC_IN"
    for layer in layers:
        if layer.lane_wise:
            continue
        sources[layer.instance] = data
        data = layer.signal(layer.output_port)
    return sources


def create_connections(layers: list[VerilogLayer]) -> dict[str, str]:
    """Destination and source of each connection inside the network.

    Data and DATA_VALID run from each layer to the next one, combinational
    layers only pass the data. A layer which reads by address is connected to
    the read port of the layer before (ADR_IN to ADR_OUT, DATA_OUT through the
    layers without clock to DATA_IN), or gets DATA_IN from a multiplexer on the
    vector of the layer before (see create_assignments). A layer which provides
    the vector of its results has fixed addresses at ADR_OUT. MOD_RDY of each clocked
    layer goes to NEXT_RDY of the clocked layer before it, NEXT_RDY of the
    network goes to the last one. Further inputs of the layers are tied to zero.
    The output of the network is connected to the read port of the last layer
    (ADR_OUT and DATA_OUT of the network), if the last layer has output_direct. Otherwise
    DATA_OUT is driven by a multiplexer (see create_assignments).
    """
    connections: dict[str, str] = {}
    data, valid = "VEC_IN", "DO_CALC"
    lane = ""
    producer: VerilogLayer | None = None
    clocked: list[VerilogLayer] = []
    for layer in layers:
        if layer.lane_wise:
            connections[layer.signal("A")] = lane
            lane = layer.signal("Q")
            continue
        if layer.module.reads_by_address:
            if layer.direct and producer is not None:
                connections[producer.signal("ADR_OUT")] = layer.signal("ADR_IN")
                connections[layer.signal("DATA_IN")] = lane
            elif layer.address_input:
                connections["ADR_IN"] = layer.signal("ADR_IN")
                connections[layer.signal("DATA_IN")] = "DATA_IN"
            else:
                connections[layer.signal("DATA_IN")] = layer.signal("DATA_IN")
        else:
            connections[layer.signal(layer.input_port)] = data
        data = layer.signal(layer.output_port)
        if not layer.module.is_clocked:
            continue
        for name in ("CLK_SYS", "RSTN", "EN"):
            connections[layer.signal(name)] = name
        connections[layer.signal("DO_CALC")] = valid
        valid = layer.signal("DATA_VALID")
        for port in layer.module.ports.values():
            if (
                port.direction == "input"
                and port.name not in _CONTROL_PORTS
                and port.name not in _INPUT_PORTS
            ):
                connections[layer.signal(port.name)] = "'d0"
        if layer.serves_vector:
            connections[layer.signal("ADR_OUT")] = layer.signal("ADR_OUT")
        producer = layer if layer.module.provides_read_port else None
        lane = layer.signal("DATA_OUT") if producer is not None else ""
        clocked.append(layer)

    for layer, following in zip(clocked, clocked[1:], strict=False):
        connections[layer.signal("NEXT_RDY")] = following.signal("MOD_RDY")
    if clocked:
        connections[clocked[-1].signal("NEXT_RDY")] = "NEXT_RDY"
    if layers[-1].output_direct and producer is not None:
        connections[producer.signal("ADR_OUT")] = "ADR_OUT"
        connections["DATA_OUT"] = lane
    connections["DATA_VALID"] = valid
    connections["MOD_RDY"] = clocked[0].signal("MOD_RDY") if clocked else "NEXT_RDY"
    return connections
