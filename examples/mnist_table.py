"""Trains the MNIST model several times and builds the FPGA designs for reporting the hardware utilization."""

import argparse
import csv
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count
from importlib.resources import files
from pathlib import Path
from shutil import copy2, rmtree
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from fpga_build_tools import VivadoJobs

from elasticai.creator.file_generation import find_project_root
from elasticai.creator.nn import Sequential
from elasticai.creator.nn import fxp as nn_creator
from elasticai.creator.testing.cocotb_runner import run_cocotb_sim
from elasticai.creator_plugins import skeleton
from elasticai.creator_plugins.mlp_engine.model import sequential_parameters
from elasticai.creator_plugins.skeleton.hw_function_id import (
    VerilogHwFunctionIdUpdater,
)
from elasticai.creator_plugins.mlp_engine.src.mlp_engine import (
    computation_cycles,
    hardware_forward,
)

sys.path.insert(0, str(find_project_root() / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnist import load_data  # noqa: E402

DOCKER = VivadoJobs()
MULT_CONFIGS = ((1, False), (4, False), (1, True), (4, True))
CONV_MULT_CONFIGS = ((1, False), (2, False), (1, True), (2, True))
ONLY_VARIANTS: tuple[str, ...] = ()
NAME = "mnist"

TOTAL_BITS = 8
FRAC_BITS = 6

DIMENSIONS = (14 * 14, 32, 10)
CONV_CH_IN = 1
CONV_LENGTH = DIMENSIONS[0]
CONV_STRIDE = 6
CONV_CH_OUT = 8
CONV_KERNEL = 8
CONV_POOL = 4
POOLS = ("max", "avg")
FUSE = (True, False)
CONV_LENGTH_OUT = (CONV_LENGTH - CONV_KERNEL) // CONV_STRIDE + 1
CONV_FEATURES = CONV_CH_OUT * (CONV_LENGTH_OUT // CONV_POOL)
PART = "xc7s15ftgb196-2"
COLUMNS = (
    "run",
    "type",
    "luts",
    "ffs",
    "dsps",
    "f7_muxes",
    "f8_muxes",
    "bram",
    "wns_ns",
    "fmax_mhz",
    "power_w",
    "dynamic_power_w",
    "clock_cycles",
    "latency_us",
    "energy_uj",
    "dynamic_energy_uj",
    "accuracy",
    "status",
)
HEADER = (
    ("Type", None),
    ("LUTs", "luts"),
    ("FFs", "ffs"),
    ("DSPs", "dsps"),
    ("F7 MUXES", "f7_muxes"),
    ("F8 MUXES", "f8_muxes"),
    ("BRAM", "bram"),
    ("WNS [ns]", "wns_ns"),
    ("Fmax [MHz]", "fmax_mhz"),
    ("Power [W]", "power_w"),
    ("Dynamic Power [W]", "dynamic_power_w"),
    ("Clock Cycles", "clock_cycles"),
    ("Latency [us]", "latency_us"),
    ("Energy [uJ/Inf.]", "energy_uj"),
    ("Dynamic Energy [uJ/Inf.]", "dynamic_energy_uj"),
    ("Accuracy [%]", "accuracy"),
)
REPORT_PATTERNS = {
    "luts": r"\| Slice LUTs\*?\s*\|\s*(\d+)",
    "ffs": r"\| Slice Registers\s*\|\s*(\d+)",
    "dsps": r"\| DSPs\s*\|\s*(\d+)",
    "f7_muxes": r"\| F7 Muxes\s*\|\s*(\d+)",
    "f8_muxes": r"\| F8 Muxes\s*\|\s*(\d+)",
    "bram": r"\| Block RAM Tile\s*\|\s*([\d.]+)",
}


class Variant(NamedTuple):
    name: str
    label: str
    top: str
    clock_port: str
    mode: str = "ooc"
    net_cell: str = ""
    family: str = ""
    num_mult: int = 1
    use_lut_mult: bool = False
    conv: bool = False
    linear: bool = False
    pool: str = ""
    fuse: bool = True


FAMILIES = (
    (
        "mlp_engine_array",
        "MLP Engine (Array)",
        f"MLP_ENGINE_ARRAY_{NAME.upper()}",
        DIMENSIONS[:-1],
        False,
        False,
    ),
    (
        "mlp_engine_bram",
        "MLP Engine (BRAM)",
        f"MLP_ENGINE_BRAM_{NAME.upper()}",
        DIMENSIONS[:-1],
        False,
        False,
    ),
    (
        "linear_array",
        "Linear (Array)",
        f"{NAME.upper()}_LINEAR",
        DIMENSIONS[:-1],
        False,
        True,
    ),
    (
        "linear_bram",
        "Linear (BRAM)",
        f"{NAME.upper()}_LINEAR",
        DIMENSIONS[:-1],
        False,
        True,
    ),
    (
        "conv1d_array",
        "Conv1D (Array)",
        f"{NAME.upper()}_CONV",
        (CONV_CH_IN * CONV_KERNEL, CONV_FEATURES),
        True,
        False,
    ),
    (
        "conv1d_bram",
        "Conv1D (BRAM)",
        f"{NAME.upper()}_CONV",
        (CONV_CH_IN * CONV_KERNEL, CONV_FEATURES),
        True,
        False,
    ),
)


def mult_suffix(num_mult: int, use_lut_mult: bool) -> str:
    return f"_{'lut' if use_lut_mult else 'dsp'}{num_mult}"


def pooling_options(conv: bool) -> tuple[str, ...]:
    """Pooling types of the variants of a family (the pooling is part of the convolution)."""
    return POOLS if conv else ("",)


def pooling_suffix(pool: str, fuse: bool = True) -> str:
    return f"_{pool}" + ("" if fuse else "_split") if pool else ""


def pooling_label(pool: str, fuse: bool) -> str:
    if not pool:
        return ""
    return f"{pool.capitalize()}Pool {CONV_POOL}{'' if fuse else ' (own module)'}, "


def fuse_options(conv: bool) -> tuple[bool, ...]:
    """Pooling in the convolution (True) and as own module behind it (False)"""
    return FUSE if conv else (True,)


VARIANTS = tuple(
    Variant(
        f"{name}{pooling_suffix(pool, fuse)}{mult_suffix(num_mult, use_lut_mult)}",
        f"{label} ({pooling_label(pool, fuse)}{num_mult} mult., {'LUT' if use_lut_mult else 'DSP'})",
        top,
        "CLK_SYS",
        family=name,
        num_mult=num_mult,
        use_lut_mult=use_lut_mult,
        conv=conv,
        linear=linear,
        pool=pool,
        fuse=fuse,
    )
    for name, label, top, sizes, conv, linear in FAMILIES
    for pool in pooling_options(conv)
    for fuse in fuse_options(conv)
    for num_mult, use_lut_mult in (CONV_MULT_CONFIGS if conv else MULT_CONFIGS)
    if all(size % num_mult == 0 for size in sizes)
)
BOARD_DIR = find_project_root() / "utils" / "template" / "fpga_env5"
SKELETON_FILE = Path(str(files(skeleton))) / "verilog" / "skeleton_network.v"
BOARD_VARIANTS = tuple(
    variant._replace(
        name=f"{variant.name}",
        top="TOP_MODULE",
        mode="full",
        net_cell="NETWORK",
    )
    for variant in VARIANTS
)
ALL_VARIANTS = VARIANTS + BOARD_VARIANTS
NETWORK_TOPS = {variant.name: variant.top for variant in VARIANTS}
BOARD_FILES = (
    "top_module.v",
    "spi_slave_wclk.v",
    "spi_middleware.v",
    "skeleton_network.v",
    "test_dut.v",
)


def train(model, loader, preprocess, device, epochs: int) -> None:
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss_fn(model(preprocess(xb)), yb).backward()
            optimizer.step()


def accuracy(model, data, preprocess, device) -> float:
    model.eval()
    with torch.no_grad():
        x, y = (tensor.to(device) for tensor in data.dataset.tensors)
        return (model(preprocess(x)).argmax(dim=1) == y).float().mean().item()


def hardware_accuracy(model_fxp, data, preprocess) -> float:
    """Accuracy of the integer model of the MLP engine, calculated for all samples at once.

    :param model_fxp: Trained fixed-point network
    :param data: Data loader of the validation data
    :param preprocess: Preprocessing of the images
    :return: Share of correctly classified samples
    """
    params = sequential_parameters(model_fxp, num_mult=1)
    bits, frac, acc_bits = params["BITWIDTH"], params["FRAC_WIDTH"], params["ACC_WIDTH"]
    thresholds, values = params["ACT"]
    dims, memory = params["LAYER_DIMS"], params["PARAMS"]
    images, labels = data.dataset.tensors
    with torch.no_grad():
        x = preprocess(images.cpu()).double().numpy()
    low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    x = np.clip(np.round(x * 2**frac), low, high).astype(np.int64)
    first = x[0].tolist()
    offset = 0
    for layer, (n_in, n_out) in enumerate(zip(dims[:-1], dims[1:])):
        bias = np.array(memory[offset : offset + n_out], dtype=np.int64)
        weights = np.array(
            memory[offset + n_out : offset + n_out + n_in * n_out], dtype=np.int64
        ).reshape(n_out, n_in)
        offset += n_out + n_in * n_out
        acc = (bias << frac) + ((1 << frac) >> 1) + x @ weights.T
        acc = (acc + 2 ** (acc_bits - 1)) % 2**acc_bits - 2 ** (acc_bits - 1)
        x = np.clip(acc >> frac, low, high)
        if params["LAYER_ACT"][layer]:
            index = np.searchsorted(np.array(thresholds), x, side="left")
            x = np.array(values)[index]
    assert x[0].tolist() == hardware_forward(params, first), "integer model differs"
    return float((x.argmax(axis=1) == labels.numpy()).mean())


def vector_input_wrapper(variant: Variant) -> str:
    """Verilog wrapper which reads the vector VEC_IN of the simulation with the read port of the network.

    :param variant: Design, its network reads the input values by address
    :return: Verilog code of the module NETWORK_VECTOR_INPUT (ports like the network with the vector VEC_IN)
    """
    lanes = variant.num_mult
    bits_adr = DIMENSIONS[0].bit_length()
    bits_adr_out = DIMENSIONS[-1].bit_length()
    return f"""module NETWORK_VECTOR_INPUT(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output wire MOD_RDY,
    input wire NEXT_RDY,
    input wire signed [{DIMENSIONS[0] * TOTAL_BITS - 1}:0] VEC_IN,
    input wire [{bits_adr_out - 1}:0] ADR_OUT,
    output wire signed [{TOTAL_BITS - 1}:0] DATA_OUT,
    output wire DATA_VALID
);
    wire [{lanes * bits_adr - 1}:0] adr_in;
    wire signed [{lanes * TOTAL_BITS - 1}:0] data_in;
    genvar lane;
    for (lane = 0; lane < {lanes}; lane = lane + 1) begin : g_read
        assign data_in[lane*{TOTAL_BITS} +: {TOTAL_BITS}] = VEC_IN[adr_in[lane*{bits_adr} +: {bits_adr}]*{TOTAL_BITS} +: {TOTAL_BITS}];
    end
    {NETWORK_TOPS[variant.name]} dut (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(DO_CALC),
        .MOD_RDY(MOD_RDY),
        .NEXT_RDY(NEXT_RDY),
        .ADR_IN(adr_in),
        .DATA_IN(data_in),
        .ADR_OUT(ADR_OUT),
        .DATA_OUT(DATA_OUT),
        .DATA_VALID(DATA_VALID)
    );
endmodule
"""


def clock_cycles(variant: Variant, design_dir: Path, sim_dir: Path) -> int:
    """Clock cycles of one inference, from DO_CALC to DATA_VALID.

    The networks with one module for each layer (conv and linear) are simulated with cocotb (Icarus Verilog),
    the testbench is examples/mnist_cycles_tb.py. The result is stored in sim_dir and used again if it exists.
    For the board designs the network alone is simulated, without the files of the board. The network reads its inputs by
    address, a wrapper provides the vector for the testbench (the number of cycles does not depend on it).
    MLP engine: the cycles of one run are given by computation_cycles, the handshake adds two cycles.

    :param variant: Design, also the board design
    :param design_dir: Folder of the Verilog files of the design
    :param sim_dir: Folder of the simulation of the design
    :return: Number of clock cycles of one inference
    """
    if not (variant.conv or variant.linear):
        return computation_cycles(DIMENSIONS, variant.num_mult) + 2
    result = sim_dir / "cycles.json"
    if not result.exists():
        rmtree(sim_dir, ignore_errors=True)
        sim_dir.mkdir(parents=True)
        wrapper = sim_dir / "network_vector_input.v"
        wrapper.write_text(vector_input_wrapper(variant))
        run_cocotb_sim(
            src_files=sorted(
                file for file in design_dir.rglob("*.v") if file.name not in BOARD_FILES
            )
            + [wrapper],
            top_module_name="NETWORK_VECTOR_INPUT",
            cocotb_test_module="mnist_cycles_tb",
            en_debug_mode=False,
            build_sim_dir=sim_dir,
        )
        (sim_dir / "waveforms.vcd").unlink(missing_ok=True)
    return int(json.loads(result.read_text())["cycles"])


def simulate_all(run_dir: Path, variants: tuple[Variant, ...]) -> None:
    """Simulates the designs of one run in parallel, the results are stored in the folders of the simulations.

    The simulations run in their own processes, so they can run while the Vivado jobs are running.

    :param run_dir: Folder of the run
    :param variants: Designs to simulate
    """
    workers = max(1, (cpu_count() or 2) - 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                clock_cycles,
                variant,
                run_dir / "designs" / variant.name,
                run_dir / "sim" / variant.name,
            )
            for variant in variants
        ]
        for future in futures:
            future.result()


def performance(cycles: int, values: dict, period: float) -> dict[str, float]:
    """Clock cycles, latency and energy per inference of one design.

    The clock period is the constraint, or longer if the timing is not met (WNS < 0).

    :param cycles: Clock cycles of one inference
    :param values: Values of the reports of the design (WNS, power, ...)
    :param period: Clock period of the constraint in ns
    :return: Clock cycles, latency, Fmax and energies (as far as the values allow)
    """
    effective_period = period - min(values.get("wns_ns", 0.0), 0.0)
    latency_us = cycles * effective_period / 1000
    result = {"clock_cycles": float(cycles), "latency_us": latency_us}
    if "wns_ns" in values:
        result["fmax_mhz"] = 1000 / (period - values["wns_ns"])
    if "power_w" in values:
        result["energy_uj"] = values["power_w"] * latency_us
    if "dynamic_power_w" in values:
        result["dynamic_energy_uj"] = values["dynamic_power_w"] * latency_us
    return result


def build_board_designs(run_dir: Path) -> None:
    """Copies each design into its own folder together with the board files of the ENV5.

    The skeleton comes from the skeleton plugin. The hash of the Verilog files of the network is
    written into it, the skeleton can read it out in its registers HASH_0 to HASH_7.

    test_dut.v is made from the template: the network (parallel ports) is instantiated by
    test_dut.v and connected to SKELETON_NETWORK. The constraints io.xdc (clock period) are
    written when submitting.
    """
    tops = {variant.name: variant.top for variant in VARIANTS}
    sizes = {
        "@SIZE_INPUT@": DIMENSIONS[0],
        "@SIZE_OUTPUT@": DIMENSIONS[-1],
        "@BITWIDTH@": TOTAL_BITS,
    }

    def fill(text: str, values: dict) -> str:
        for key, value in values.items():
            text = text.replace(key, str(value))
        return text

    for variant in BOARD_VARIANTS:
        network = variant.name
        target = run_dir / variant.name

        for name in ("top_module.v", "spi_slave_wclk.v", "spi_middleware.v"):
            copy2(BOARD_DIR / name, target)
        variant_dut = {"@NETWORK@": tops[network], "@NUM_MULT@": variant.num_mult}
        skeleton_file = target / SKELETON_FILE.name
        copy2(SKELETON_FILE, skeleton_file)
        hash_updater = VerilogHwFunctionIdUpdater(
            target, skeleton_file, lambda file: file.name not in BOARD_FILES
        )
        hash_updater.compute_id()
        hash_updater.write_id()
        dut = fill((BOARD_DIR / "dut_parallel.v.in").read_text(), variant_dut)
        text = (BOARD_DIR / "test_dut.v.in").read_text().replace("@DUT@", dut)
        (target / "test_dut.v").write_text(fill(text, sizes))


def build_designs(
    model_fxp: Sequential,
    conv_fxp: dict[str, Sequential],
    run_dir: Path,
    board: bool = False,
) -> None:
    """Writes all designs of one run into their folders.

    :param model_fxp: Trained fixed-point network (MLP)
    :param conv_fxp: Trained fixed-point networks with the convolution, one for each pooling type
    :param run_dir: Folder of the run
    :param board: Also build the board designs (_fpga)
    """
    run_dir = run_dir / "designs"
    for variant in VARIANTS:
        rmtree(run_dir / variant.name, ignore_errors=True)
        (run_dir / variant.name).mkdir(parents=True, exist_ok=True)
        use_bram = variant.family.endswith("bram")
        if variant.conv:
            conv_fxp[variant.pool].create_design(f"{NAME}_conv").save_to(
                run_dir / variant.name,
                take_vhdl=False,
                use_bram=use_bram,
                use_lut_mult=variant.use_lut_mult,
                num_mult=variant.num_mult,
                fuse_pooling=variant.fuse,
            )
            continue
        if variant.linear:
            model_fxp.create_design(f"{NAME}_linear").save_to(
                run_dir / variant.name,
                take_vhdl=False,
                use_bram=use_bram,
                use_lut_mult=variant.use_lut_mult,
                num_mult=variant.num_mult,
            )
            continue
        engine = model_fxp.create_engine(
            NAME,
            use_bram=use_bram,
            num_mult=variant.num_mult,
            use_lut_mult=variant.use_lut_mult,
        )
        engine.save_to(run_dir / variant.name, take_vhdl=False)
    if board:
        build_board_designs(run_dir)


def create_conv_models(pool: str) -> tuple[nn.Sequential, Sequential]:
    pooling_full = nn.MaxPool1d if pool == "max" else nn.AvgPool1d
    pooling_fxp = (
        nn_creator.MaxPooling1d(total_bits=TOTAL_BITS, kernel_size=CONV_POOL)
        if pool == "max"
        else nn_creator.AvgPooling1d(
            total_bits=TOTAL_BITS, frac_bits=FRAC_BITS, kernel_size=CONV_POOL
        )
    )
    model_full = nn.Sequential(
        nn.Conv1d(CONV_CH_IN, CONV_CH_OUT, CONV_KERNEL, stride=CONV_STRIDE),
        pooling_full(CONV_POOL),
        nn.LeakyReLU(),
        nn.Flatten(),
        nn.Linear(CONV_FEATURES, DIMENSIONS[-1]),
    )
    model_fxp = Sequential(
        nn_creator.Conv1d(
            total_bits=TOTAL_BITS,
            frac_bits=FRAC_BITS,
            in_channels=CONV_CH_IN,
            out_channels=CONV_CH_OUT,
            kernel_size=CONV_KERNEL,
            stride=CONV_STRIDE,
        ),
        pooling_fxp,
        nn_creator.LeakyReLU2(total_bits=TOTAL_BITS, frac_bits=FRAC_BITS),
        nn_creator.Flatten1d(total_bits=TOTAL_BITS),
        nn_creator.Linear(
            total_bits=TOTAL_BITS,
            frac_bits=FRAC_BITS,
            in_features=CONV_FEATURES,
            out_features=DIMENSIONS[-1],
        ),
    )
    with torch.no_grad():
        model_fxp(torch.zeros(1, CONV_CH_IN, CONV_LENGTH))
    return model_full, model_fxp


def create_linear_models() -> tuple[nn.Sequential, Sequential]:
    model_full = nn.Sequential(
        nn.Linear(DIMENSIONS[0], DIMENSIONS[1]),
        nn.LeakyReLU(),
        nn.Linear(DIMENSIONS[1], DIMENSIONS[2]),
    )
    model_fxp = Sequential(
        nn_creator.Linear(
            total_bits=TOTAL_BITS,
            frac_bits=FRAC_BITS,
            in_features=DIMENSIONS[0],
            out_features=DIMENSIONS[1],
        ),
        nn_creator.LeakyReLU2(total_bits=TOTAL_BITS, frac_bits=FRAC_BITS),
        nn_creator.Linear(
            total_bits=TOTAL_BITS,
            frac_bits=FRAC_BITS,
            in_features=DIMENSIONS[1],
            out_features=DIMENSIONS[2],
        ),
    )
    return model_full, model_fxp


def run_training_and_build(
    path: Path, run: int, epochs: int, board: bool, train_loader, valid_loader, device
) -> Path:
    rmtree(path, ignore_errors=True)
    run_dir = path / f"run_{run:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(run)
    preprocess = nn.Sequential(nn.MaxPool2d(kernel_size=2), nn.Flatten())

    print("Train linear models (full, fxp)")
    model_full, model_fxp = create_linear_models()
    results = {}
    for key, model in (("lin_full", model_full), ("lin_fxp", model_fxp)):
        model.to(device)
        train(model, train_loader, preprocess.to(device), device, epochs)
        results[key] = accuracy(model, valid_loader, preprocess, device)
        model.cpu()
    results["engine"] = hardware_accuracy(model_fxp, valid_loader, preprocess.cpu())

    print("Train conv models (full, fxp)")
    preprocess_conv = nn.Sequential(
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Unflatten(1, (CONV_CH_IN, CONV_LENGTH)),
    )
    conv_fxp = {}
    conv_states = {}
    for pool in POOLS:
        conv_full, conv_fxp[pool] = create_conv_models(pool)
        for key, model in (
            (f"conv_{pool}_full", conv_full),
            (f"conv_{pool}_fxp", conv_fxp[pool]),
        ):
            model.to(device)
            train(model, train_loader, preprocess_conv.to(device), device, epochs)
            results[key] = accuracy(model, valid_loader, preprocess_conv, device)
            model.cpu()
            conv_states[key] = model.state_dict()
    (run_dir / "accuracy.json").write_text(json.dumps(results, indent=2))
    torch.save(
        {
            "lin_full": model_full.state_dict(),
            "lin_fxp": model_fxp.state_dict(),
        }
        | conv_states,
        run_dir / "models.pt",
    )
    conv_text = ", ".join(
        f"Conv1d + {pool.capitalize()}Pool = {100 * results[f'conv_{pool}_full']:.2f} % (full), "
        f"{100 * results[f'conv_{pool}_fxp']:.2f} % (fxp, layer)"
        for pool in POOLS
    )
    print(
        f"\nrun {run}: Accuracy - "
        f"Linear = {100 * results['lin_full']:.2f} % (full), {100 * results['lin_fxp']:.2f} % (fxp, layer), {100 * results['engine']:.2f} % (fxp, engine), "
        f"{conv_text}",
        flush=True,
    )
    print(f"run {run}: Build all hardware designs")
    build_designs(model_fxp, conv_fxp, run_dir, board)
    return run_dir / "designs"


def selected_variants(board: bool) -> tuple[Variant, ...]:
    """The variants to submit and collect.

    :param board: The board designs (with the suffix _fpga) instead of the networks alone
    :return: The selected variants, only those with a name part of ONLY_VARIANTS if given
    """
    variants = BOARD_VARIANTS if board else VARIANTS
    if not ONLY_VARIANTS:
        return variants
    return tuple(
        variant
        for variant in variants
        if any(part in variant.name for part in ONLY_VARIANTS)
    )


def job_name(run_dir: Path, variant: Variant) -> str:
    return f"{NAME}_{run_dir.parts[-2]}_{variant.name}"


def submit(run_dir: Path, variant: Variant, period: float) -> None:
    if job_status(job_name(run_dir, variant)) == "running":
        print(f"{job_name(run_dir, variant)} is running, not submitted again")
        return
    if variant.mode == "full":
        constraints = (
            (BOARD_DIR / "io.xdc.in").read_text().replace("@PERIOD@", str(period))
        )
        (run_dir / variant.name / "io.xdc").write_text(constraints)
    options = {}
    if variant.net_cell:
        options["NET_CELL"] = variant.net_cell
    if variant.mode != "full":
        options["STOP"] = "synth"
    DOCKER.submit(
        name=job_name(run_dir, variant),
        source=run_dir / variant.name,
        top=variant.top,
        part=PART,
        period=period,
        mode=variant.mode,
        clock_port=variant.clock_port,
        **options,
    )


def job_status(name: str) -> str:
    text = DOCKER.job_status(name)
    return text.split()[0] if text.startswith(("done", "running")) else text


def wait_for_job(name: str, wait: bool) -> str:
    job = DOCKER.jobs / name
    while True:
        if (job / "DONE").exists():
            return "done"
        if (job / "FAILED").exists():
            return (job / "STATUS").read_text().strip()
        if not wait:
            return "pending"
        time.sleep(5)


def parse_reports(folder: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    utilization = next(
        (
            folder / name
            for name in (
                "utilization_net_impl.rpt",
                "utilization_impl.rpt",
                "utilization_synth.rpt",
            )
            if (folder / name).exists()
        ),
        folder / "utilization_impl.rpt",
    )
    if utilization.exists():
        text = utilization.read_text()
        for key, pattern in REPORT_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                values[key] = float(match.group(1))
    timing = folder / "timing_impl.rpt"
    if not timing.exists():
        timing = folder / "timing_synth.rpt"
    if timing.exists():
        lines = timing.read_text().splitlines()
        for index, line in enumerate(lines):
            if "WNS(ns)" in line and index + 2 < len(lines):
                values["wns_ns"] = float(lines[index + 2].split()[0])
                break
    power = folder / "power.rpt"
    if power.exists():
        text = power.read_text()
        match = re.search(r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)", text)
        if match:
            values["power_w"] = float(match.group(1))
        match = re.search(r"\| Dynamic \(W\)\s*\|\s*([\d.]+)", text)
        if match:
            values["dynamic_power_w"] = float(match.group(1))
    return values


def collect_variant(run_dir: Path, variant: Variant, wait: bool, period: float) -> dict:
    name = job_name(run_dir / "designs", variant)
    status = wait_for_job(name, wait)
    row: dict = {"run": int(run_dir.name.split("_")[1]), "type": variant.label}
    row["status"] = status
    cycles = clock_cycles(
        variant, run_dir / "designs" / variant.name, run_dir / "sim" / variant.name
    )
    row |= performance(cycles, row, period)
    if (DOCKER.jobs / name / "out").exists():
        reports = run_dir / "reports" / variant.name
        DOCKER.fetch(name, reports)
        row |= parse_reports(reports)
        row |= performance(cycles, row, period)
    return row


def accuracy_rows(run_dir: Path) -> list[dict]:
    results = json.loads((run_dir / "accuracy.json").read_text())
    run = int(run_dir.name.split("_")[1])
    return (
        [
            {"run": run, "type": "Full", "accuracy": results["lin_full"]},
            {
                "run": run,
                "type": f"FxP({TOTAL_BITS},{FRAC_BITS})",
                "accuracy": results["lin_fxp"],
            },
        ]
        + (
            [
                {
                    "run": run,
                    "type": "MLP Engine (integer model)",
                    "accuracy": results["engine"],
                }
            ]
            if "engine" in results
            else []
        )
        + [
            row
            for pool in POOLS
            if f"conv_{pool}_full" in results
            for row in (
                {
                    "run": run,
                    "type": f"Conv {pool.capitalize()}Pool Full",
                    "accuracy": results[f"conv_{pool}_full"],
                },
                {
                    "run": run,
                    "type": f"Conv {pool.capitalize()}Pool FxP({TOTAL_BITS},{FRAC_BITS})",
                    "accuracy": results[f"conv_{pool}_fxp"],
                },
            )
        ]
    )


def format_cell(rows: list[dict], key: str) -> str:
    values = [row[key] for row in rows if key in row]
    if not values:
        return ""
    if key == "accuracy":
        values = [100 * value for value in values]
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f} ± {spread:.2f}"


def write_summary(out: Path, rows: list[dict]) -> None:
    with (out / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    types = list(dict.fromkeys(row["type"] for row in rows))
    lines = [
        "| " + " | ".join(title for title, _ in HEADER) + " |",
        "|" + "---|" * len(HEADER),
    ]
    listing = []
    for type_name in types:
        selected = [row for row in rows if row["type"] == type_name]
        cells = [format_cell(selected, key) for _, key in HEADER[1:]]
        lines.append("| " + " | ".join([type_name] + cells) + " |")
        listing.append(type_name)
        for (title, _), cell in zip(HEADER[1:], cells):
            if cell:
                listing.append(f"  {title}: {cell}")
        listing.append("")
    print("\nReport Output:")
    print("\n".join(listing))


def collect(
    out: Path,
    vivado: bool,
    collect: bool,
    period: float,
    variants: tuple[Variant, ...] = VARIANTS,
) -> None:
    rows: list[dict] = []
    for run_dir in sorted(out.glob("run_*")):
        if not (run_dir / "accuracy.json").exists():
            continue
        rows += accuracy_rows(run_dir)
        if collect or vivado:
            print(f"{run_dir.name}: Simulate the designs with cocotb", flush=True)
            simulate_all(run_dir, variants)
            for variant in variants:
                rows.append(collect_variant(run_dir, variant, vivado, period))
    write_summary(out, rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs", type=int, default=1, help="Number of repetitions of all steps"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs to train the neural network",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=2048,
        help="Define the batch-size for updating params during training",
    )
    parser.add_argument(
        "--period", type=float, default=10.0, help="Define the FPGA clock period in ns"
    )
    parser.add_argument(
        "--vivado",
        default=False,
        action="store_true",
        help="also build, submit and collect the board designs",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=(),
        metavar="TEXT",
        help="Only submit and collect the designs whose name contains one of these parts, e.g. avg_dsp2",
    )
    parser.add_argument(
        "--collect",
        default=False,
        action="store_true",
        help="Only collecting the reports from last run",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ONLY_VARIANTS = tuple(args.only)
    data = find_project_root() / "examples" / "mnist_data"
    out = find_project_root() / "build" / "mnist"

    if not args.collect:
        print("\nLoad MNIST data")
        train_loader, valid_loader = load_data(data, args.batch)
        device = torch.device("mps" if torch.mps.is_available() else "cpu")
        for run in range(args.runs):
            run_dir = run_training_and_build(
                out, run, args.epochs, args.vivado, train_loader, valid_loader, device
            )
            if args.vivado:
                print(f"run {run}: Sending the files to Vivado Docker and wait")
                for variant in selected_variants(args.vivado):
                    submit(run_dir, variant, args.period)

    collect(
        out=out,
        vivado=args.vivado,
        collect=args.collect,
        period=args.period,
        variants=selected_variants(args.vivado),
    )
