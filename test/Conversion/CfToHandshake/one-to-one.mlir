// RUN: dynamatic-opt --func-maximize-ssa --lower-cf-to-handshake --remove-operation-names %s --split-input-file | FileCheck %s

// CHECK-LABEL: handshake.func @bitreverse(
// CHECK-SAME:    %[[ARG:.*]]: <i8>, %[[START:.*]]: <>) -> (out0: <i8>, end: <>) {
// CHECK:         %[[REVERSED:.*]] = bitreverse %[[ARG]] {handshake.bb = 0 : ui32} : <i8> to <i8>
// CHECK:         end {handshake.bb = 0 : ui32} %[[REVERSED]], %[[START]] : <i8>, <>
func.func @bitreverse(%arg0: i8) -> i8 {
  %0 = llvm.intr.bitreverse(%arg0) : (i8) -> i8
  return %0 : i8
}
