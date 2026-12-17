// RUN: %dynamatic-c-to-mlir > %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,SOUND,%dep-props < %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,PRECISE < %t/res.mlir

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @carried_raw(
void carried_raw(int arr[N]) {
  for (int i = 1; i < N; i++) {
    // CHECK: %[[TEMP:[^ =,]+]] = memref.load %arg0
    // SOUND-SAME: handshake.name = "[[LOAD:[^"]+]]"
    // PRECISE-NOT: handshake.deps
    // PRECISE-SAME: {{$}}
    arr[i] = arr[i-1];
    // CHECK: memref.store %[[TEMP]], %arg0
    // SOUND-SAME: handshake.deps =
    // RELAXED-SAME: {dstAccess : "[[LOAD]]", loopDepth : [[#]], distance : [[#]], isActive : true}
    // STRICT-SAME: {dstAccess : "[[LOAD]]", loopDepth : 1, distance : 1, isActive : true}
  }
}
