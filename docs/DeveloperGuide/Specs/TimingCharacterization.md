# Timing Characterization of the Units

This document describes how the delays of the units in the [timing information file](https://github.com/EPFL-LAP/dynamatic/blob/main/data/components.json) are obtained. See [this doc](../CompilerIntrinsics/TimingInformation.md) for the timing model itself.

## Usage

```sh
python3 tools/unit-characterization/characterize.py --vivado <vivado executable> \
  --clock-period 4 [--units handshake.addi ...] [--bitwidths 32 64] [-j 16]
```

Examples, with `V` the path to the Vivado executable:

```sh
# Characterize every supported unit at all its bitwidths, at 4 ns.
python3 tools/unit-characterization/characterize.py --vivado $V

# Characterize the adder and the multiplexer only, at 6 ns, with 16 parallel
# Vivado runs.
python3 tools/unit-characterization/characterize.py --vivado $V --clock-period 6 \
  --units handshake.addi handshake.mux -j 16

# Characterize every unit at 32 bits only.
python3 tools/unit-characterization/characterize.py --vivado $V --bitwidths 32

# Characterize the FloPoCo floating-point units instead of Vivado's.
python3 tools/unit-characterization/characterize.py --vivado $V --fpu-impl flopoco \
  --units handshake.addf handshake.mulf

# List the supported units, the key of their timing model, and their bitwidths.
bin/unit-characterization-gen --list --fpu-impl vivado
```

The script writes the delays into `data/components.json` (or `--timing-file`), and leaves the other fields of the file untouched. It changes the file only when every point succeeds. Each unit and bitwidth (a "point") gets its own directory under `build/unit-characterization` (or `--work-dir`, which must be empty), with the generated RTL, the Vivado script, and its log.

The floating-point units are characterized with one implementation (`--fpu-impl`, `vivado` by default), and their timing models are those of that implementation (e.g., `handshake.addf.vivado`). The Vivado IP cores are created during synthesis by the Vivado that runs the characterization.

## Method

For each point:

1. `unit-characterization-gen` writes a Handshake function that instantiates the unit alone (`unit.mlir`), and the role (data or condition) and width of each of its ports (`ports.json`). `unit-characterization-gen --list` prints the supported units, the key of their timing model, and their bitwidths.
2. As in the flow, `--handshake-set-unit-impl-attr` sets the latency of a pipelined unit and the internal delay of a floating-point unit from the timing file and the clock period. The function is then lowered to HW and exported with the default backend (`export-rtl` with `data/rtl-config-vhdl.json`), as the entity `unit`.
3. The entity `top` registers every port of `unit`, e.g., for addi:

```
                              top
        +----------------------------------------------+
        |   lhs_in_reg    +--------+   result_raw      |
  lhs ----->[FF]--------->|  unit  |----------->[FF]------> result
        |                 | (addi) |                   |
        |                 +--------+                   |
        +----------------------------------------------+
```

4. Vivado places and routes `top` out of context under the clock. The delay of a class is the worst path from the register of one of its inputs, through `unit`, to the register of one of its outputs, minus the clock-to-output delay of the source register. It covers the unit's logic and the routing into it.

The classes are those of the timing file: `data` (per bitwidth), `valid`, `ready`, and the paths between handshake signals and conditions (`VR`, `CV`, `CR`, `VC`, `VD`). A class without a path is stored as 0. A pipelined unit has no path through it for `data`; instead, the `data` delays of its `inport` (inputs to the first internal registers) and `outport` (last internal registers to the outputs) are stored, which the buffer placement uses for pipelined units.

## Limitations

- The `valid` and `ready` delays of the `inport` and `outport` of pipelined units are not characterized, as the buffer placement does not use them.
- Delays that are mostly routing (e.g., one-bit handshake paths) vary by up to about 0.2 ns with the placement.
- The load and store units are not characterized, as they need a memory interface.
