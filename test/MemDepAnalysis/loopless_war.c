// RUN: %dynamatic-c-to-mlir > %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,SOUND,%dep-props < %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,PRECISE < %t/res.mlir

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @loopless_war(
int loopless_war(int arr[N], int i) {
  // CHECK: %[[CONST:[^ =,]+]] = arith.constant 42

  // CHECK: memref.load %arg0
  // SOUND-SAME: handshake.deps =
  // RELAXED-SAME: {dstAccess : "[[STORE:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  // STRICT-SAME: {dstAccess : "[[STORE:[^"]+]]", loopDepth : 0, distance : 0, isActive : true}
  int x = arr[i];

  // CHECK: memref.store %[[CONST]], %arg0
  // SOUND-SAME: handshake.name = "[[STORE]]"
  // PRECISE-NOT: handshake.deps
  // PRECISE-SAME: {{$}}
  arr[0] = 42;
  return x;
}
