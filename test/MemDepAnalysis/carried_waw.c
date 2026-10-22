// RUN: %dynamatic-c-to-mlir | FileCheck %s

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @carried_waw(
void carried_waw(int arr[N]) {
  for (int i = 1; i < N; i++) {
    // CHECK: memref.store %{{[^ =,]+}}, %arg0
    // CHECK-NOT: handshake.deps
    // CHECK-SAME: handshake.name = "[[STORE:[^"]+]]"
    arr[i-1] = 21;

    // CHECK: memref.store %{{[^ =,]+}}, %arg0
    // CHECK-SAME: handshake.deps =
    // CHECK-SAME: {dstAccess : "[[STORE]]", loopDepth : [[#]], distance : [[#]], isActive : true}
    arr[i] = 42;
  }
}
