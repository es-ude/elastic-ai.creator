# Skeleton

**Translation Stage**: *low level ir* to *vhdl*

This skeleton implementation is the middleware-facing top-level adapter for inference. The current architecture is controller-led and frame-oriented:

1. `skeleton` handles the middleware/SPI protocol.
2. `skeleton_inference_controller` orchestrates input buffering, network execution, and output readback.
3. `skeleton_frame_ingress` accepts input bytes and streams logical samples into the controller.
4. `skeleton_network_runner` feeds the network and captures its outputs.

## Generics

When creating a new skeleton instance, set the following generic parameters:

| name | type | meaning |
|---|---|---|
| `DATA_IN_WIDTH` | `int` | Number of bits per input sample |
| `DATA_IN_DEPTH` | `int` | Number of input samples |
| `DATA_OUT_WIDTH` | `int` | Number of bits per output sample |
| `DATA_OUT_DEPTH` | `int` | Number of output samples |

These parameters determine the logical width and depth of the internal buffers and the external byte-addressable transport.

## Padding Behaviour

Input and output transport data are byte-aligned. Logical samples remain `DATA_IN_WIDTH` / `DATA_OUT_WIDTH` wide inside the inference path, while the middleware-facing storage is padded to the next whole byte.

## Network Interface

The network is expected to follow the same port contract used by the `shift_register` plugin:

```vhdl
--8<-- "src/elasticai/creator_plugins/skeleton/vhdl/skeleton.vhd:11:38"
```

### Current Scope

The implementation currently supports frame ingress only. Streaming ingress is planned separately.

### Example

For a 1d-cnn processing a time series with three input channels, twelve bits per input channel and time step, and a total of 120 time steps, set `DATA_IN_WIDTH=12` and `DATA_IN_DEPTH=3*120`. The middleware stores transport bytes, while the inference path consumes logical samples at width `DATA_IN_WIDTH` and produces byte-padded output for readback.



## Hardware Function ID 

The `HW_FUNCTION_ID` uniquely identifies a hw design. It is set in the
skeleton hardware module (hence the name). The skeleton id is 16 byte
long. To ensure uniqueness the id is obtained by running blake2b on all
files except for the skeleton_pkg itself. This way equal hw designs will
always have an equal id, while being able to tell different designs
apart.

The algorithm is basically as follows

    file_digests := []
    FOR file in files
        file_digests.append(hash(file))
    END FOR
    file_digests := sort(file_hashes)
    skeleton_id := hash(file_digests)

The hash of a VHDL file (`.vhd`, `.vhdl`) ignores comments and white space, so the id stays the same
if only comments or the formatting of a file change. Other files are hashed as they are.

### Hw Function ID in VHDL

In VHDL we include the hardware function id as a constant from a package
called `skeleton_pkg`.

## Verilog skeleton for networks

`verilog/skeleton_network.v` (`SKELETON_NETWORK`) is the skeleton for a network with a read port for the
input values and the parallel output vector (generated Verilog networks, MLP engine). It speaks the SPI
protocol of the test environment (24 bit frame) and holds the input values in a distributed RAM, which the
network reads by address (`NET_ADR_IN`, `NET_DATA_IN`). The address map is described in the header of the file.
The rest of the board design of the ENV5 (top module, SPI middleware, `test_dut.v.in`) stays in
`utils/template/fpga_env5`.

### Hash of the network

`VerilogHwFunctionIdUpdater` in `hw_function_id.py` calculates a 64 bit hash of the Verilog files of the
generated network (`calculate_verilog_hash`) and writes it into the line
`localparam [63:0] NETWORK_HASH = 64'h...;` of the skeleton. Comments and white space of the files are not
part of the hash, the relative paths of the files are. The skeleton itself (and, with `file_filter`, other
files of the board design) is not part of it. The registers `HASH_0 ... HASH_7` (addresses 7 to 14 of the
register area) give the hash byte by byte, most significant byte first, so the bytes are in the order of
the hex digits of the hash.

```python
skeleton_file = build_dir / "skeleton_network.v"
copy2(Path(str(files(skeleton))) / "verilog" / "skeleton_network.v", skeleton_file)
updater = VerilogHwFunctionIdUpdater(build_dir, skeleton_file)
updater.compute_id()
updater.write_id()
print(updater.id.hex())
```

Call it after all files of the network are generated; the hash is 0 as long as it is not set.

## HW accelerator meta description 

```toml
--8<-- "src/elasticai/creator_plugins/skeleton/meta.toml"
```
