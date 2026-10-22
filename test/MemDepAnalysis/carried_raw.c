// RUN: %dynamatic-c-to-mlir | FileCheck %s

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @carried_raw(
void carried_raw(int arr[N]) {
  for (int i = 1; i < N; i++) {
    // CHECK: %[[TEMP:[^ =,]+]] = memref.load %arg0
    // CHECK-NOT: handshake.deps
    // CHECK-SAME: handshake.name = "[[LOAD:[^"]+]]"
    arr[i] = arr[i-1];
    // CHECK: memref.store %[[TEMP]], %arg0
    // CHECK-SAME: handshake.deps =
    // CHECK-SAME: {dstAccess : "[[LOAD]]", loopDepth : [[#]], distance : [[#]], isActive : true}
  }
}
