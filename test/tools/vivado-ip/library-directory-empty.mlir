// hls-verifier stops with an error, before it starts the simulator and compares
// the outputs, when the directory of the simulation libraries of the Vivado IP
// cores has no library.

// RUN: rm -rf %t && mkdir -p %t/sim/HDL_SRC %t/sim/HLS_VERIFY %t/empty-lib-dir
// RUN: cd %t/sim/HLS_VERIFY && not %hls-verifier --sim-path=%t/sim --kernel-name=kernel --handshake-mlir=%s --simulator=vsim --vivado-fpu --vivado-sim-lib-dir=%t/empty-lib-dir 2>&1 | FileCheck %s

// CHECK: no simulation library of the Vivado IP cores in '{{.*}}/empty-lib-dir'
// CHECK: Failed to generate Simulation Script
// CHECK-NOT: C and VHDL outputs

handshake.func @kernel(%start: <>) -> (end: <>) {
  end %start : <>
}
