// RUN: %dynamatic-c-to-mlir | FileCheck %s

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @loopless_war(
int loopless_war(int arr[N], int i) {
  // CHECK: %[[CONST:[^ =,]+]] = arith.constant 42

  // CHECK: memref.load %arg0
  // CHECK-SAME: handshake.deps =
  // CHECK-SAME: {dstAccess : "[[STORE:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  int x = arr[i];

  // CHECK: memref.store %[[CONST]], %arg0
  // CHECK-NOT: handshake.deps
  // CHECK-SAME: handshake.name = "[[STORE]]"
  arr[0] = 42;
  return x;
}
