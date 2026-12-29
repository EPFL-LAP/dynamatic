// RUN: split-file %s %t

// No variant of addf meets the clock period: the fastest one is used.
// RUN: dynamatic-opt %t/circuit.mlir --handshake-set-unit-impl-attr="target-period=1.5 timing-models=%t/timing.json impl=vivado" -o /dev/null 2>&1 | FileCheck %s --check-prefix=CP15

// The variant with an internal delay of 2 ns meets the clock period.
// RUN: dynamatic-opt %t/circuit.mlir --handshake-set-unit-impl-attr="target-period=2.5 timing-models=%t/timing.json impl=vivado" -o /dev/null 2>&1 | FileCheck %s --check-prefix=CP25 --allow-empty

//--- circuit.mlir
handshake.func @kernel(%a: <f32>, %b: <f32>, %start: <>) -> (out0: <f32>, end: <>) {
  // CP15: warning: no vivado implementation of this unit meets the clock period (1.50 ns); the fastest one (internal delay 2.00 ns) is used, so the circuit cannot meet the clock period
  // CP25-NOT: warning
  %0 = addf %a, %b {handshake.name = "addf0"} : <f32>
  end %0, %start : <f32>, <>
}

//--- timing.json
{
  "handshake.addf.vivado": {
    "latency": {"0": {"32": {"2.0": 4.0, "3.0": 2.0}}},
    "delay": {"data": {"32": 0.0}, "valid": {"1": 0.5}, "ready": {"1": 0.5},
              "VR": 0.5, "CV": 0.0, "CR": 0.0, "VC": 0.0, "VD": 0.0},
    "inport": {"delay": {"data": {"32": 0.0}, "valid": {"1": 0.0}, "ready": {"1": 0.0}}},
    "outport": {"delay": {"data": {"32": 0.0}, "valid": {"1": 0.0}, "ready": {"1": 0.0}}}
  }
}
