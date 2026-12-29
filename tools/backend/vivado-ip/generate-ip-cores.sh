#!/bin/bash

# Generates the Vivado floating-point IP cores and compiles their simulation
# libraries with ModelSim. It is not part of the build: run it once before
# using the Vivado floating-point units (see
# docs/DeveloperGuide/Specs/FloatingPointUnits.md), and again after changing
# the version of Vivado or of ModelSim.
#
# Argument: path of the Vivado installation, the directory that holds Vivado's
# settings script (settings64.sh). The commands of ModelSim (vlib, vmap, vcom,
# and vlog) must be in the path.
#
# Example, from Dynamatic's top-level directory:
#   tools/backend/vivado-ip/generate-ip-cores.sh /tools/Xilinx/Vivado/2024.2
#
# The script checks the tools, then runs generate-ip-cores.tcl in Vivado, which
# does all the work (see its description). Vivado runs in the directory
# vivado-ip of Dynamatic's build directory, so that all the files that it
# writes stay there; the simulation script (simulate.sh) gives the directory of
# the simulation libraries, build/vivado-ip/modelsim-lib, to hls-verifier.

if [[ $# -ne 1 ]]; then
  echo "Usage: tools/backend/vivado-ip/generate-ip-cores.sh <path of Vivado>
  - <path of Vivado>: the directory of the Vivado installation that holds settings64.sh and bin/vivado (e.g., /tools/Xilinx/Vivado/2024.2)
  - The commands of ModelSim/Questa (vlib, vmap, vcom, and vlog) must be in the path.
  - Instructions: section 7 of docs/UserGuide/AdvancedBuild.md
  - Online: https://epfl-lap.github.io/dynamatic/UserGuide/AdvancedBuild.html#7-vivado-floating-point-ip-cores"
  exit 1
fi
VIVADO_PATH=$1

# Directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$SCRIPT_DIR/../../../build/vivado-ip"

# Check that `VIVADO_PATH` looks like a Vivado installation: it has the
# Vivado executable and the sources that the generation reads, i.e., those of
# the floating-point IP and of the Xilinx primitives
VIVADO="$VIVADO_PATH/bin/vivado"
if [[ ! -x "$VIVADO" ]]; then
  echo "'$VIVADO_PATH' is not a Vivado installation: it has no executable bin/vivado.
  - Give the directory that holds settings64.sh and bin/vivado (e.g., /tools/Xilinx/Vivado/2024.2)."
  exit 1
fi
for REQUIRED_DIR in data/ip/xilinx/floating_point_v7_1 data/vhdl/src/unisims; do
  if [[ ! -d "$VIVADO_PATH/$REQUIRED_DIR" ]]; then
    echo "$VIVADO_PATH is not a supported Vivado installation: no directory $REQUIRED_DIR"
    exit 1
  fi
done
for MODELSIM_COMMAND in vlib vmap vcom vlog; do
  if ! command -v "$MODELSIM_COMMAND" > /dev/null; then
    echo "ModelSim not found: no command $MODELSIM_COMMAND in the path"
    exit 1
  fi
done

echo "Generating the Vivado floating-point IP cores with $VIVADO"
# The files of an earlier run are removed: Vivado would keep them next to the
# new ones
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR" && cd "$OUTPUT_DIR" || exit 1
"$VIVADO" -mode batch -nojournal -log vivado.log \
  -source "$SCRIPT_DIR/generate-ip-cores.tcl" > /dev/null
if [[ $? -ne 0 ]]; then
  echo "Failed to generate the Vivado floating-point IP cores, see $OUTPUT_DIR/vivado.log"
  exit 1
fi
