// RUN: %dynamatic-c-to-mlir > %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,SOUND,%dep-props < %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,PRECISE < %t/res.mlir

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @loopless_raw(
int loopless_raw(int arr[N], int i) {
  // CHECK: %[[CONST:[^ =,]+]] = arith.constant 42

  // CHECK: memref.store %[[CONST]], %arg0
  // SOUND-SAME: handshake.deps =
  // RELAXED-SAME: {dstAccess : "[[LOAD:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  // STRICT-SAME: {dstAccess : "[[LOAD:[^"]+]]", loopDepth : 0, distance : 0, isActive : true}
  arr[0] = 42;

  // CHECK: memref.load %arg0
  // SOUND-SAME: handshake.name = "[[LOAD]]"
  // PRECISE-NOT: handshake.deps
  // PRECISE-SAME: {{$}}
  return arr[i];
}
