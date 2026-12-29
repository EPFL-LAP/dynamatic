"""Characterizes the delays of Dynamatic's units with Vivado.

For each unit and bitwidth, unit-characterization-gen instantiates the unit
alone in a handshake function, whose RTL is exported with the default backend
(export-rtl with data/rtl-config-vhdl.json) as the entity `unit`. The entity
`top` registers every input and every output of `unit` (data, valid, and ready
signals alike), and Vivado places and routes `top` out of context under the
clock, with a script (vivado.tcl) written for each unit and bitwidth. For
example, for addi, the input lhs and the output result (the other ports are
registered alike):

                              top
        +----------------------------------------------+
        |   lhs_in_reg    +--------+   result_raw      |
  lhs ----->[FF]--------->|  unit  |----------->[FF]------> result
        |                 | (addi) |                   |
        |                 +--------+                   |
        +----------------------------------------------+

A delay of a class is the worst path from the FF of one of its inputs, through
`unit`, to the FF of one of its outputs, minus the clock-to-output delay of the
source FF, so that it covers the unit's logic and the routing into it. For
example, the data delay of addi is the worst path from the FF of lhs or rhs to
the FF of result.

The delays are merged into the timing file (data/components.json); the other
fields of the file are left untouched.
"""

import argparse
import datetime
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# Tcl procedures of the Vivado script that measure the delays on the routed
# design.
TCL_PROCEDURES = r"""
# Registers of `top` for the ports `names` of `unit`, `kind` being `in` or
# `out` (e.g., the input register of `lhs` is `lhs_in_reg_reg[*]`). Every port
# has one, as the registers are marked dont_touch.
proc registers {names kind} {
  set cells {}
  foreach name $names {
    set portCells [get_cells -quiet -filter IS_SEQUENTIAL "${name}_${kind}_reg_reg*"]
    if {[llength $portCells] == 0} { error "no $kind register for the port $name" }
    lappend cells {*}$portCells
  }
  return $cells
}

# Registers inside `unit` (e.g., the pipeline stages of a multiplier, mapped to
# DSP slices).
proc internalRegisters {} {
  set cells [get_cells -quiet -hierarchical -filter {IS_SEQUENTIAL && NAME =~ dut/*}]
  if {[llength $cells] == 0} { error "no register inside the unit" }
  return $cells
}

# The worst path from the cells `from` to the cells `to`, or an empty list when
# no path connects them.
proc worstPath {from to} {
  return [lindex [get_timing_paths -quiet -from $from -to $to -max_paths 1 -nworst 1] 0]
}

# Data path delay of `path` without the clock-to-output delay of its source
# register, which is the first cell delay of the path, e.g.,
# `FDRE (Prop_fdre_C_Q)         0.204     0.741 r  lhs_in_reg_reg[3]/Q`.
proc delayAfterClockToOut {path} {
  set report [report_timing -of_objects $path -return_string]
  if {![regexp {\(Prop_\w+_C_Q\)\s+([0-9.]+)} $report -> clockToOut]} {
    error "no clock-to-output delay in the path [get_property NAME $path]"
  }
  return [expr {[get_property DATAPATH_DELAY $path] - $clockToOut}]
}

# Delay of the worst path between the input registers of `src` and the output
# registers of `dst`, without the clock-to-output delay of the source register,
# or -1 when no path connects them.
proc pathDelay {src dst} {
  set path [worstPath [registers $src in] [registers $dst out]]
  if {$path eq ""} { return -1 }
  return [delayAfterClockToOut $path]
}

# Delay of the worst path between the input registers of `src` and the
# registers inside `unit`, without the clock-to-output delay of the source
# register, or -1 when no path connects them.
proc inportDelay {src} {
  set path [worstPath [registers $src in] [internalRegisters]]
  if {$path eq ""} { return -1 }
  return [delayAfterClockToOut $path]
}

# Delay of the worst path between the registers inside `unit` and the output
# registers of `dst`, or -1 when no path connects them. The clock-to-output
# delay of the source register is part of `unit`, so it is kept.
proc outportDelay {dst} {
  set path [worstPath [internalRegisters] [registers $dst out]]
  if {$path eq ""} { return -1 }
  return [get_property DATAPATH_DELAY $path]
}
"""

# Bitwidths of the data channels that each unit is characterized for.
BITWIDTHS = [1, 2, 4, 8, 16, 32, 64]


def rtl_ports(ports):
    """Returns the ports of the entity `unit` that export-rtl writes for the
    one-unit function, without the clock and the reset, as (name, is input,
    width) tuples, with width 0 for a single-bit handshake signal.

    `ports` holds the roles and widths of the function's data ports, as
    unit-characterization-gen writes them. export-rtl turns a data channel `x`
    into the signals `x`, `x_valid`, and `x_ready` (`x_ready` going the other
    way), and the control channels `start` and `end` into the last two only.
    """
    result = []

    def channel(name, is_input, data_width):
        if data_width:
            result.append((name, is_input, data_width))
        result.append((f"{name}_valid", is_input, 0))
        result.append((f"{name}_ready", not is_input, 0))

    for direction, is_input, control in (("inputs", True, "start"), ("outputs", False, "end")):
        for port in ports[direction]:
            channel(port["name"], is_input, port["width"])
        channel(control, is_input, 0)
    return result


def write_top(ports, path):
    """Writes the entity `top`, which registers every port of `unit`.

    The register of an input port `p` of `unit` is `p_in_reg`, the one of an
    output port `p_out_reg`; the delays are measured between them.
    """
    def vhdl_type(width):
        return f"std_logic_vector({width - 1} downto 0)" if width else "std_logic"

    # Each register is marked with Vivado's DONT_TOUCH attribute, which keeps
    # the signal and the register driving it as they are through synthesis and
    # implementation: the register is not removed when `unit` ignores the
    # input, not merged with an equivalent register, and not absorbed into the
    # logic of `unit` or replicated. The measurement relies on one register per
    # port of `unit`.
    outer, signals, regs, assigns, port_map = [], ["  attribute dont_touch : string;"], [], [], []
    for name, is_input, width in ports:
        reg = f"{name}_in_reg" if is_input else f"{name}_out_reg"
        if is_input:
            outer.append(f"    {name} : in {vhdl_type(width)};")
            signals.append(f"  signal {name}_in_reg : {vhdl_type(width)};")
            regs.append(f"      {name}_in_reg <= {name};")
            port_map.append(f"      {name} => {name}_in_reg,")
        else:
            outer.append(f"    {name} : out {vhdl_type(width)};")
            signals.append(f"  signal {name}_out_reg, {name}_raw : {vhdl_type(width)};")
            regs.append(f"      {name}_out_reg <= {name}_raw;")
            assigns.append(f"  {name} <= {name}_out_reg;")
            port_map.append(f"      {name} => {name}_raw,")
        signals.append(f'  attribute dont_touch of {reg} : signal is "true";')
    lines = [
        "library ieee;",
        "use ieee.std_logic_1164.all;",
        "",
        "entity top is",
        "  port (",
        *outer,
        "    clk : in std_logic;",
        "    rst : in std_logic",
        "  );",
        "end entity;",
        "",
        "architecture arch of top is",
        *signals,
        "begin",
        "  process (clk) begin",
        "    if rising_edge(clk) then",
        *regs,
        "    end if;",
        "  end process;",
        *assigns,
        "  dut : entity work.unit",
        "    port map (",
        *port_map,
        "      clk => clk,",
        "      rst => rst",
        "    );",
        "end architecture;",
    ]
    path.write_text("\n".join(lines) + "\n")


def delay_classes(ports):
    """Returns, for each delay class of the timing file, the names of the ports
    of `unit` whose input registers start the class' paths, and the names of the
    ports whose output registers end them.

    `ports` holds the roles of the function's data ports, as
    unit-characterization-gen writes them.

    Example: for a mux, `ports` is

      {"inputs":  [{"name": "index", "role": "condition", "width": 1},
                   {"name": "ins_0", "role": "data", "width": 32},
                   {"name": "ins_1", "role": "data", "width": 32}],
       "outputs": [{"name": "outs", "role": "data", "width": 32}]}

    and the result is

      {"data":  (["ins_0", "ins_1"], ["outs"]),
       "valid": (["index_valid", "ins_0_valid", "ins_1_valid"], ["outs_valid"]),
       "ready": (["outs_ready"], ["index_ready", "ins_0_ready", "ins_1_ready"]),
       "VR":    (["index_valid", "ins_0_valid", "ins_1_valid"],
                 ["index_ready", "ins_0_ready", "ins_1_ready"]),
       "CV":    (["index"], ["outs_valid"]),
       "CR":    (["index"], ["index_ready", "ins_0_ready", "ins_1_ready"]),
       "VC":    (["index_valid", "ins_0_valid", "ins_1_valid"], []),
       "VD":    (["index_valid", "ins_0_valid", "ins_1_valid"], ["outs"])}
    """
    def data_ports(direction, role):
        """Data signals of the `direction` ports with role `role`."""
        return [p["name"] for p in ports[direction] if p["role"] == role]

    def valid_ports(direction):
        """Valid signals of all `direction` ports."""
        return [f"{p['name']}_valid" for p in ports[direction]]

    def ready_ports(direction):
        """Ready signals of all `direction` ports."""
        return [f"{p['name']}_ready" for p in ports[direction]]

    # Data outputs include conditions (e.g., the index of a control merge).
    data_outs = data_ports("outputs", "data") + data_ports("outputs", "condition")
    # clang-format off
    return {
        "data":  (data_ports("inputs", "data"),       data_outs),
        "valid": (valid_ports("inputs"),              valid_ports("outputs")),
        "ready": (ready_ports("outputs"),             ready_ports("inputs")),
        "VR":    (valid_ports("inputs"),              ready_ports("inputs")),
        "CV":    (data_ports("inputs", "condition"),  valid_ports("outputs")),
        "CR":    (data_ports("inputs", "condition"),  ready_ports("inputs")),
        "VC":    (valid_ports("inputs"),              data_ports("outputs", "condition")),
        "VD":    (valid_ports("inputs"),              data_outs),
    }
    # clang-format on


def write_vivado_script(args, hdl_dir, classes, uses_vivado_ip, delays_json, path):
    """Writes the Vivado script that places and routes the entity `top` (in
    `hdl_dir`) out of context under the clock, and writes the delay of each
    class of `classes` (see delay_classes) that has ports at both ends to
    `delays_json`, -1 for a class without any path between them.

    For a pipelined unit, recognized by its data class having no path, it
    also writes the port delays of the data ports that the timing file models:
    `inport`, from the data inputs to the first registers inside the unit, and
    `outport`, from the last registers inside the unit to the data outputs.

    A unit that uses the Vivado floating-point IP cores (`uses_vivado_ip`) has
    them created as in tools/dynamatic/scripts/synthesize.sh.
    """
    xdc = hdl_dir / "period.xdc"
    xdc.write_text(f"create_clock -name clk -period {args.clock_period} [get_ports clk]\n")
    lines = [
        f"set_part {args.part}",
        f"foreach f [glob {hdl_dir}/*.vhd] {{ read_vhdl -vhdl2008 $f }}",
        *([f"set fpo_ver 7.1"]
          + [f"source {f}" for f in sorted((args.dynamatic_dir / "tools/backend/vivado-ip/ip-cores")
                                           .glob("*.tcl"))]
          if uses_vivado_ip else []),
        f"read_xdc {xdc}",
        f"synth_design -top top -part {args.part} -mode out_of_context",
        "opt_design",
        "place_design",
        "phys_opt_design",
        "route_design",
        "phys_opt_design",
        TCL_PROCEDURES,
        "set entries {}",
    ]
    # Example: `lappend entries "\"data\": [pathDelay {lhs rhs} {result}]"`
    for class_name, (src, dst) in classes.items():
        # A class without ports at one end (e.g., CV of a unit without
        # condition) has no path, and is not measured.
        if not src or not dst:
            continue
        lines.append(f'lappend entries "\\"{class_name}\\": [pathDelay {{{" ".join(src)}}} '
                     f'{{{" ".join(dst)}}}]"')
    data_ins, data_outs = classes["data"]
    lines += [
        f'if {{[pathDelay {{{" ".join(data_ins)}}} {{{" ".join(data_outs)}}}] < 0}} {{',
        f'  lappend entries "\\"inport\\": [inportDelay {{{" ".join(data_ins)}}}]"',
        f'  lappend entries "\\"outport\\": [outportDelay {{{" ".join(data_outs)}}}]"',
        "}",
    ]
    # The measurements are written to `delays_json` as one JSON object, e.g.,
    # for addi at 32 bits (VD has ports at both ends, but no path):
    # `{"data": 1.284, "valid": 0.365, "ready": 0.474, "VR": 0.365, "VD": -1}`
    lines += [
        f"set fp [open {delays_json} w]",
        'puts $fp "\\{[join $entries {, }]\\}"',
        "close $fp",
    ]
    path.write_text("\n".join(lines) + "\n")


def characterize_point(args, unit_name, timing_key, width):
    """Characterizes `unit_name` for one bitwidth; returns the delays of its
    classes, with None for a class without any path.

    As in the flow, the latency of a pipelined unit, and the internal delay of
    a floating-point unit, come from the timing file for the clock period. A
    pipelined unit has no path through it for the classes whose paths cross
    its pipeline (e.g., data), so they get None, like any class without a path.
    Instead, its data port delays are returned as the classes `inport` and
    `outport` (see write_vivado_script).
    """
    point_dir = args.work_dir / f"{unit_name.split('.')[-1]}_{width}"
    hdl_dir = point_dir / "hdl"
    hdl_dir.mkdir(parents=True)

    def run(cmd, log):
        with open(point_dir / log, "w") as f:
            if subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=point_dir).returncode:
                raise RuntimeError(f"{unit_name} ({width} bits): {Path(cmd[0]).name} failed, "
                                   f"see {point_dir / log}")

    bin_dir = args.dynamatic_dir / "bin"
    run([bin_dir / "unit-characterization-gen", unit_name, str(width), point_dir,
         f"--fpu-impl={args.fpu_impl}"], "unit-characterization-gen.log")
    with open(point_dir / "hw.mlir", "w") as f:
        set_attributes = (f"--handshake-set-unit-impl-attr=target-period={args.clock_period} "
                          f"timing-models={args.timing_file} impl={args.fpu_impl}")
        if subprocess.run([bin_dir / "dynamatic-opt", point_dir / "unit.mlir", set_attributes,
                           "--lower-handshake-to-hw"], stdout=f, cwd=point_dir).returncode:
            raise RuntimeError(f"{unit_name} ({width} bits): lowering to HW failed")
    run([bin_dir / "export-rtl", point_dir / "hw.mlir", hdl_dir,
         args.dynamatic_dir / "data/rtl-config-vhdl.json", "--dynamatic-path",
         args.dynamatic_dir, "--hdl", "vhdl"], "export-rtl.log")

    ports = json.loads((point_dir / "ports.json").read_text())
    write_top(rtl_ports(ports), hdl_dir / "top.vhd")
    classes = delay_classes(ports)
    write_vivado_script(args, hdl_dir, classes, timing_key.endswith(".vivado"),
                        point_dir / "delays.json", point_dir / "vivado.tcl")
    run([args.vivado, "-mode", "batch", "-nojournal", "-source", point_dir / "vivado.tcl"],
        "vivado.log")
    # A class that was not measured, or without a path, has no delay.
    delays = json.loads((point_dir / "delays.json").read_text())
    measured = list(classes) + [port for port in ("inport", "outport") if port in delays]
    return {class_name: (round(delays[class_name], 3) if delays.get(class_name, -1) >= 0
                         else None)
            for class_name in measured}


def merge_into_timing_file(args, results):
    """Writes the delays of `results` ({unit: {width: {class: delay}}}) into
    the timing file."""
    timing = json.loads(args.timing_file.read_text())
    record = {
        "tool": "vivado " + args.vivado_version,
        "part": args.part,
        "clock_period": args.clock_period,
        "date": datetime.date.today().isoformat(),
        "method": "registered ports, data path delay minus clock-to-output",
    }
    for unit_name, per_width in results.items():
        delay = timing.setdefault(unit_name, {}).setdefault("delay", {})

        def worst(class_name):
            """Returns the worst delay of the class `class_name` over all bitwidths;
            a class without any path has no delay to report: 0.0 in the file."""
            values = [d[class_name] for d in per_width.values() if d[class_name] is not None]
            return max(values, default=0.0)
        delay["data"] = {str(w): (d["data"] or 0.0) for w, d in sorted(per_width.items())}
        delay["valid"] = {"1": worst("valid")}
        delay["ready"] = {"1": worst("ready")}
        for class_name in ("VR", "CV", "CR", "VC", "VD"):
            delay[class_name] = worst(class_name)
        # The data port delays of a pipelined unit, per bitwidth.
        for port in ("inport", "outport"):
            if any(port in d for d in per_width.values()):
                port_delay = timing[unit_name].setdefault(port, {}).setdefault("delay", {})
                port_delay["data"] = {str(w): (d[port] or 0.0) for w, d in sorted(per_width.items())}
        timing[unit_name]["characterization"] = record
    args.timing_file.write_text(json.dumps(timing, indent=2) + "\n")


def main():
    repo = SCRIPT_DIR.parents[1]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dynamatic-dir", type=Path, default=repo)
    parser.add_argument("--vivado", default="vivado", help="Vivado executable")
    parser.add_argument("--part", default="xc7k160tfbg484-2")
    parser.add_argument("--clock-period", type=float, default=4.0, help="in ns")
    parser.add_argument("--fpu-impl", default="vivado", choices=["vivado", "flopoco"],
                        help="implementation of the floating-point units")
    parser.add_argument("--units", nargs="*", help="units to characterize (default: all "
                        "that unit-characterization-gen --list prints)")
    parser.add_argument("--bitwidths", nargs="*", type=int, default=BITWIDTHS)
    parser.add_argument("--work-dir", type=Path, default=repo / "build/unit-characterization")
    parser.add_argument("--timing-file", type=Path, default=repo / "data/components.json")
    parser.add_argument("-j", "--jobs", type=int, default=8, help="parallel Vivado runs")
    args = parser.parse_args()
    # The tools run in the directory of each point, so relative paths would
    # break.
    for name in ("dynamatic_dir", "work_dir", "timing_file"):
        setattr(args, name, getattr(args, name).resolve())

    if args.work_dir.exists() and any(args.work_dir.iterdir()):
        sys.exit(f"error: {args.work_dir} is not empty; remove it or pass another --work-dir")
    version = subprocess.run([args.vivado, "-version"], capture_output=True, text=True)
    if version.returncode:
        sys.exit(f"error: cannot run {args.vivado}")
    args.vivado_version = version.stdout.split()[1]

    # Each line holds a unit, the key of its timing model, and its bitwidths,
    # e.g., `handshake.addf handshake.addf.vivado 32`.
    listing = subprocess.run([args.dynamatic_dir / "bin/unit-characterization-gen", "--list",
                              f"--fpu-impl={args.fpu_impl}"],
                             capture_output=True, text=True, check=True).stdout
    supported = {}
    for line in listing.splitlines():
        unit_name, timing_key, widths = line.split()
        supported[unit_name] = (timing_key, [int(w) for w in widths.split(",")])
    args.units = args.units or list(supported)
    if unsupported := [u for u in args.units if u not in supported]:
        sys.exit(f"error: unsupported units: {' '.join(unsupported)}")
    # The flow can only use a unit for the bitwidths that its latency in the
    # timing file covers, e.g., up to 32 bits for `{"0": {"32": {...}}}`.
    timing = json.loads(args.timing_file.read_text())

    def max_bitwidth(timing_key):
        latency = timing.get(timing_key, {}).get("latency", {}).get("0", {})
        return max((int(w) for w in latency), default=0)

    points, skipped = [], []
    for u in args.units:
        for w in args.bitwidths:
            if w not in supported[u][1]:
                continue
            (points if w <= max_bitwidth(supported[u][0]) else skipped).append((u, w))
    if skipped:
        print("skipped, as the latency in the timing file does not cover them: "
              + ", ".join(f"{u} ({w} bits)" for u, w in skipped))
    results, failures = {}, []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(characterize_point, args, u, supported[u][0], w): (u, w)
                   for u, w in points}
        for future, (unit_name, width) in futures.items():
            timing_key = supported[unit_name][0]
            try:
                results.setdefault(timing_key, {})[width] = future.result()
                print(f"{timing_key} {width}: {results[timing_key][width]}")
            except Exception as error:
                failures.append(str(error))
    if failures:
        sys.exit("error: the timing file is unchanged, because these points failed:\n  "
                 + "\n  ".join(failures))
    merge_into_timing_file(args, results)


if __name__ == "__main__":
    main()
