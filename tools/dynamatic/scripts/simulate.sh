#!/bin/bash

source "$1"/tools/dynamatic/scripts/utils.sh

# ============================================================================ #
# Variable definitions
# ============================================================================ #

# Script arguments
DYNAMATIC_DIR=$1
SRC_DIR=$2
OUTPUT_DIR=$3
KERNEL_NAME=$4
VIVADO_PATH=$5
VIVADO_FPU=$6
SIMULATOR_NAME=$7
HDL_TYPE=$8
TIMEOUT=$9

# Generated directories/files
SIM_DIR="$(realpath "$OUTPUT_DIR/sim")"
C_SRC_DIR="$SIM_DIR/C_SRC"
C_OUT_DIR="$SIM_DIR/C_OUT"
COSIM_HDL_SRC_DIR="$SIM_DIR/HDL_SRC"
COSIM_HDL_OUT_DIR="$SIM_DIR/HDL_OUT"
INPUT_VECTORS_DIR="$SIM_DIR/INPUT_VECTORS"
HLS_VERIFY_DIR="$SIM_DIR/HLS_VERIFY"
IO_GEN_BIN="$SIM_DIR/C_SRC/$KERNEL_NAME-io-gen"

# Shortcuts
HDL_DIR="$OUTPUT_DIR/hdl"
CLANGXX_BIN="$DYNAMATIC_DIR/bin/clang++"
HLS_VERIFIER_BIN="$DYNAMATIC_DIR/bin/hls-verifier"
RESOURCE_DIR="$DYNAMATIC_DIR/tools/hls-verifier/resources"

# ============================================================================ #
# Simulation flow
# ============================================================================ #

# Reset simulation directory
rm -rf "$SIM_DIR" && mkdir -p "$SIM_DIR"

# Create simulation directories
mkdir -p "$C_SRC_DIR" "$C_OUT_DIR" "$COSIM_HDL_SRC_DIR" "$COSIM_HDL_OUT_DIR" \
    "$INPUT_VECTORS_DIR" "$HLS_VERIFY_DIR"

# Copy integration header to a C source subdirectory so that its relative path
# is correct with respect to the source file containing the kernel 
DYN_INCLUDE_DIR="$C_SRC_DIR/dynamatic"
mkdir "$DYN_INCLUDE_DIR"
cp "$DYNAMATIC_DIR/include/dynamatic/Integration.h" "$DYN_INCLUDE_DIR"

# Copy VHDL module and VHDL components to dedicated folder
cp "$HDL_DIR/"*.vhd "$COSIM_HDL_SRC_DIR" 2> /dev/null
cp "$HDL_DIR/"*.v "$COSIM_HDL_SRC_DIR" 2> /dev/null

# Whether the circuit has floating-point units that instantiate the Vivado IP
# cores: the generator alone does not tell, as a circuit may have no
# floating-point unit, and then needs none of the checks below
USES_VIVADO_IP=false
if [ "$VIVADO_FPU" = "true" ] && \
    grep -q "fpu_impl<vivado>" "$OUTPUT_DIR/comp/handshake_export.mlir" 2> /dev/null; then
  USES_VIVADO_IP=true
fi

# Simulation libraries of the Vivado IP cores, which
# tools/backend/vivado-ip/generate-ip-cores.sh compiles
VIVADO_SIM_LIB_DIR="$DYNAMATIC_DIR/build/vivado-ip/modelsim-lib"
if [ "$USES_VIVADO_IP" = "true" ]; then
  # The simulation libraries of the IP cores are encrypted, so only the
  # simulators that Vivado supports can read them
  [ "$SIMULATOR_NAME" = "vsim" ]
  exit_on_fail "The Vivado floating-point units can only be simulated with ModelSim/Questa, not $SIMULATOR_NAME.
  - Simulate with ModelSim/Questa: simulate --simulator vsim
  - Or use the FloPoCo floating-point units: set-fp-units-generator flopoco"
  [ -d "$VIVADO_SIM_LIB_DIR" ]
  exit_on_fail "The simulation libraries of the Vivado IP cores are not generated in $VIVADO_SIM_LIB_DIR.
  - Generate them once: tools/backend/vivado-ip/generate-ip-cores.sh <path of Vivado>
  - The commands of ModelSim/Questa (vlib, vmap, vcom, and vlog) must be in the path.
  - Instructions: section 7 of docs/UserGuide/AdvancedBuild.md
  - Online: https://epfl-lap.github.io/dynamatic/UserGuide/AdvancedBuild.html#7-vivado-floating-point-ip-cores
  - Or use the FloPoCo floating-point units: set-fp-units-generator flopoco"
  # The global module of the Xilinx primitives, which the IP cores need
  cp "$VIVADO_PATH/data/verilog/src/glbl.v" "$COSIM_HDL_SRC_DIR/glbl.v" 2> /dev/null
  exit_on_fail "'$VIVADO_PATH' is not a Vivado installation: it has no data/verilog/src/glbl.v.
  - Give the directory of the Vivado installation that holds settings64.sh: set-vivado-path <path of Vivado> (e.g., /tools/Xilinx/Vivado/2024.2)"
fi

# Copy sources to dedicated folder
cp "$SRC_DIR/$KERNEL_NAME.c" "$C_SRC_DIR" 
# Suppress the error if the header file does not exist (it is optional).
cp "$SRC_DIR/$KERNEL_NAME.h" "$C_SRC_DIR" 2> /dev/null

# Copy TB supplementary files (memory model, etc.)
if [ "$HDL_TYPE" = "verilog" ]; then
  cp "$RESOURCE_DIR/templates_verilog/template_tb_join.v" "$COSIM_HDL_SRC_DIR/tb_join.v"
  cp "$RESOURCE_DIR/templates_verilog/template_two_port_RAM.sv" "$COSIM_HDL_SRC_DIR/two_port_RAM.sv"
  cp "$RESOURCE_DIR/templates_verilog/template_single_argument.sv" "$COSIM_HDL_SRC_DIR/single_argument.sv"
  cp "$RESOURCE_DIR/modelsim.ini" "$HLS_VERIFY_DIR/modelsim.ini"
  cp "$RESOURCE_DIR/verilator_main.cpp" "$HLS_VERIFY_DIR/verilator_main.cpp"
else
  cp "$RESOURCE_DIR/templates_vhdl/template_tb_join.vhd" "$COSIM_HDL_SRC_DIR/tb_join.vhd"
  cp "$RESOURCE_DIR/templates_vhdl/template_two_port_RAM.vhd" "$COSIM_HDL_SRC_DIR/two_port_RAM.vhd"
  cp "$RESOURCE_DIR/templates_vhdl/template_single_argument.vhd" "$COSIM_HDL_SRC_DIR/single_argument.vhd"
  cp "$RESOURCE_DIR/templates_vhdl/template_simpackage.vhd" "$COSIM_HDL_SRC_DIR/simpackage.vhd"
  cp "$RESOURCE_DIR/modelsim.ini" "$HLS_VERIFY_DIR/modelsim.ini"
fi

# Compile kernel's main function to generate inputs and golden outputs for the
# simulation
"$CLANGXX_BIN" "$SRC_DIR/$KERNEL_NAME.c" -D HLS_VERIFICATION \
  -DHLS_VERIFICATION_PATH="$SIM_DIR" -I "$DYNAMATIC_DIR/include" \
  -Wno-deprecated -o "$IO_GEN_BIN"
exit_on_fail "Failed to build kernel for IO gen." "Built kernel for IO gen." 

# Generate IO
"$IO_GEN_BIN"
exit_on_fail "Failed to run kernel for IO gen." "Ran kernel for IO gen." 

# Simulate and verify design
echo_info "Launching simulation ($SIMULATOR_NAME)"
cd "$HLS_VERIFY_DIR"
if [ "$USES_VIVADO_IP" = "true" ]; then
  "$HLS_VERIFIER_BIN" \
  --sim-path="$SIM_DIR" \
  --kernel-name="$KERNEL_NAME" \
  --handshake-mlir="$OUTPUT_DIR/comp/handshake_export.mlir" \
  --simulator="$SIMULATOR_NAME" \
  --hdl="$HDL_TYPE" \
  --vivado-fpu \
  --vivado-sim-lib-dir="$VIVADO_SIM_LIB_DIR" \
  --timeout="$TIMEOUT" \
  > "../report.txt" 2>&1
else
  "$HLS_VERIFIER_BIN" \
  --sim-path="$SIM_DIR" \
  --kernel-name="$KERNEL_NAME" \
  --handshake-mlir="$OUTPUT_DIR/comp/handshake_export.mlir" \
  --simulator="$SIMULATOR_NAME" \
  --hdl="$HDL_TYPE" \
  --timeout="$TIMEOUT" \
  > "../report.txt" 2>&1
fi
exit_on_fail "Simulation failed" "Simulation succeeded"
