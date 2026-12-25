// RUN: %dynamatic-c-to-mlir > %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,SOUND,%dep-props < %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,PRECISE < %t/res.mlir

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @carried_waw(
void carried_waw(int arr[N]) {
  for (int i = 1; i < N; i++) {
    // CHECK: memref.store %{{[^ =,]+}}, %arg0
    // SOUND-SAME: handshake.name = "[[STORE:[^"]+]]"
    // PRECISE-NOT: handshake.deps
    // PRECISE-SAME: {{$}}
    arr[i-1] = 21;

    // CHECK: memref.store %{{[^ =,]+}}, %arg0
    // SOUND-SAME: handshake.deps =
    // RELAXED-SAME: {dstAccess : "[[STORE]]", loopDepth : [[#]], distance : [[#]], isActive : true}
    // STRICT-SAME: {dstAccess : "[[STORE]]", loopDepth : 1, distance : 1, isActive : true}
    arr[i] = 42;
  }
}
