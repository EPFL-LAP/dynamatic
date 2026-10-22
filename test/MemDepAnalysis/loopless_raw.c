// RUN: %dynamatic-c-to-mlir | FileCheck %s

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @loopless_raw(
int loopless_raw(int arr[N], int i) {
  // CHECK: %[[CONST:[^ =,]+]] = arith.constant 42

  // CHECK: memref.store %[[CONST]], %arg0
  // CHECK-SAME: handshake.deps =
  // CHECK-SAME: {dstAccess : "[[LOAD:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  arr[0] = 42;

  // CHECK: memref.load %arg0
  // CHECK-NOT: handshake.deps
  // CHECK-SAME: handshake.name = "[[LOAD]]"
  return arr[i];
}
