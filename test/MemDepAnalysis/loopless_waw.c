// RUN: %dynamatic-c-to-mlir | FileCheck %s

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @loopless_waw(
void loopless_waw(int arr[N], int i) {
  // CHECK: %[[CONST_A:[^ =,]+]] = arith.constant 21
  // CHECK: %[[CONST_B:[^ =,]+]] = arith.constant 42

  // CHECK: memref.store %[[CONST_A]], %arg0
  // CHECK-SAME: handshake.deps =
  // CHECK-SAME: {dstAccess : "[[STORE_B:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  arr[0] = 21;

  // CHECK: memref.store %[[CONST_B]], %arg0
  // CHECK-NOT: handshake.deps
  // CHECK-SAME: handshake.name = "[[STORE_B]]"
  arr[i] = 42;
}
