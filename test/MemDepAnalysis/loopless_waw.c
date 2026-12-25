// RUN: %dynamatic-c-to-mlir > %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,SOUND,%dep-props < %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,PRECISE < %t/res.mlir

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @loopless_waw(
void loopless_waw(int arr[N], int i) {
  // CHECK: %[[CONST_A:[^ =,]+]] = arith.constant 21
  // CHECK: %[[CONST_B:[^ =,]+]] = arith.constant 42

  // CHECK: memref.store %[[CONST_A]], %arg0
  // SOUND-SAME: handshake.deps =
  // RELAXED-SAME: {dstAccess : "[[STORE_B:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  // STRICT-SAME: {dstAccess : "[[STORE_B:[^"]+]]", loopDepth : 0, distance : 0, isActive : true}
  arr[0] = 21;

  // CHECK: memref.store %[[CONST_B]], %arg0
  // SOUND-SAME: handshake.name = "[[STORE_B]]"
  // PRECISE-NOT: handshake.deps
  // PRECISE-SAME: {{$}}
  arr[i] = 42;
}
