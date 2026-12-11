from collections.abc import Iterable
from pathlib import Path

from elasticai.creator.nn.sequential.verilog_top import VerilogModule, parse_modules


def vector_input_wrapper(
    files: Iterable[Path],
    module: str,
    parameters: dict[str, int] | None = None,
) -> tuple[str, str]:
    """Wrapper which reads the inputs of a layer from a vector and provides all results as vector.

    A layer, a network or an MLP engine which reads its inputs by address (ADR_IN,
    DATA_IN, lanes NUM_MULT or NUM_READ_IN) is tested with a wrapper which has the vector VEC_IN instead of these two ports. The
    wrapper reads the vector (element 0 at the MSB side as in a network) with the
    addresses of the layer. A layer with a read port for its results (ADR_OUT,
    DATA_OUT) gets NUM_RD (NUM_READ_OUT for a network) = number of results and the
    fixed addresses 0 ... N-1, so DATA_OUT of the wrapper is the vector of all
    results. All other ports are passed through, a module with the vector VEC_IN
    only gets the fixed addresses.

    :param files:       Verilog files with the module
    :param module:      Name of the module
    :param parameters:  Values of parameters which differ from the defaults
    :return:            Name of the wrapper and its Verilog code
    """
    overrides = parameters or {}
    found: VerilogModule | None = None
    for file in files:
        for candidate in parse_modules(Path(file).read_text()):
            if candidate.name == module:
                found = candidate
    if found is None:
        raise ValueError(f"{module} not found")
    if not found.reads_by_address and not found.provides_read_port:
        raise ValueError(f"{module} has neither a read port for inputs nor for results")
    if found.provides_read_port:
        overrides = overrides | {found.read_parameter: found.result_count(overrides)}
    if not found.reads_by_address:
        return _output_wrapper(found, overrides)
    lanes = (found.parameters | overrides).get(
        "NUM_MULT", (found.parameters | overrides).get("NUM_READ_IN", 1)
    )
    bits_value = found.width("DATA_IN", overrides) // lanes
    bits_adr = found.width("ADR_IN", overrides) // lanes
    size = found.parameters | overrides
    if "SIZE_INPUT" in size:
        inputs = size["SIZE_INPUT"]
    elif "CH_IN" in size:
        inputs = size["CH_IN"] * size["LENGTH"]
    elif "NUM_ROWS" in size:
        inputs = size["NUM_ROWS"] * size["NUM_INPUTS"]
    else:
        inputs = size["NUM_CHANNELS"] * size["NUM_INPUTS"]

    name = f"{module}_VECTOR_INPUT"
    declarations = []
    connections = []
    for port in found.ports.values():
        if port.name in ("ADR_IN", "DATA_IN", "ADR_OUT"):
            connections.append(f"        .{port.name}({port.name.lower()})")
            continue
        width = found.width(port.name, overrides)
        bits = f"[{width - 1}:0] " if width > 1 else ""
        declarations.append(f"    {port.direction} wire {bits}{port.name}")
        connections.append(f"        .{port.name}({port.name})")
    declarations.append(f"    input wire signed [{inputs * bits_value - 1}:0] VEC_IN")
    parameter_values = ",\n".join(f"        .{k}({v})" for k, v in overrides.items())
    instance = f"{module} #(\n{parameter_values}\n    )" if overrides else module
    lines = [
        f"module {name}(",
        ",\n".join(declarations),
        ");",
        f"    wire [{lanes * bits_adr - 1}:0] adr_in;",
        f"    wire signed [{lanes * bits_value - 1}:0] data_in;",
        *_fixed_addresses(found, overrides),
        "    genvar lane;",
        f"    for (lane = 0; lane < {lanes}; lane = lane + 1) begin : g_read",
        f"        assign data_in[lane*{bits_value} +: {bits_value}] = "
        f"VEC_IN[adr_in[lane*{bits_adr} +: {bits_adr}]*{bits_value} +: {bits_value}];",
        "    end",
        f"    {instance} dut (",
        ",\n".join(connections),
        "    );",
        "endmodule",
        "",
    ]
    return name, "\n".join(lines)


def _output_wrapper(found: VerilogModule, overrides: dict[str, int]) -> tuple[str, str]:
    name = f"{found.name}_VECTOR_OUTPUT"
    declarations = []
    connections = []
    for port in found.ports.values():
        if port.name == "ADR_OUT":
            connections.append(f"        .{port.name}(adr_out)")
            continue
        width = found.width(port.name, overrides)
        bits = f"[{width - 1}:0] " if width > 1 else ""
        declarations.append(f"    {port.direction} wire {bits}{port.name}")
        connections.append(f"        .{port.name}({port.name})")
    parameter_values = ",\n".join(f"        .{k}({v})" for k, v in overrides.items())
    lines = [
        f"module {name}(",
        ",\n".join(declarations),
        ");",
        *_fixed_addresses(found, overrides),
        f"    {found.name} #(\n{parameter_values}\n    ) dut (",
        ",\n".join(connections),
        "    );",
        "endmodule",
        "",
    ]
    return name, "\n".join(lines)


def _fixed_addresses(found: VerilogModule, overrides: dict[str, int]) -> list[str]:
    if not found.provides_read_port:
        return []
    count = found.result_count(overrides)
    bits = found.width("ADR_OUT", overrides | {found.read_parameter: 1})
    return [
        f"    wire [{count * bits - 1}:0] adr_out;",
        "    genvar result;",
        f"    for (result = 0; result < {count}; result = result + 1) begin : g_adr_out",
        f"        assign adr_out[result*{bits} +: {bits}] = result;",
        "    end",
    ]


def add_vector_input_wrapper(
    fixture,
    module: str,
    files: Iterable[Path] | None = None,
    parameters: dict[str, int] | None = None,
) -> None:
    """Adds the wrapper of vector_input_wrapper to the fixture and makes it the top module.

    :param fixture:     The cocotb test fixture, its sources have to be set already
    :param module:      Name of the module which reads by address
    :param files:       Verilog files with the module, default: the files in the
                        folder verilog of the artifacts
    :param parameters:  Values of parameters which differ from the defaults
    """
    folder = fixture.get_artifact_dir()
    sources = list(files) if files is not None else sorted(folder.glob("verilog/*.v"))
    name, code = vector_input_wrapper(sources, module, parameters)
    path = folder / "wrapper" / f"{name}.v"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code)
    fixture.add_srcs(path)
    fixture.set_top_module_name(name)
