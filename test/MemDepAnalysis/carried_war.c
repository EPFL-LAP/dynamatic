// RUN: %dynamatic-c-to-mlir > %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,SOUND,%dep-props < %t/res.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,PRECISE < %t/res.mlir

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @carried_war(
void carried_war(int arr[N]) {
  for (int i = 1; i < N; i++) {
    // CHECK: %[[TEMP:[^ =,]+]] = memref.load %arg0
    // SOUND-SAME: handshake.deps =
    // RELAXED-SAME: {dstAccess : "[[STORE:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
    // STRICT-SAME: {dstAccess : "[[STORE:[^"]+]]", loopDepth : 1, distance : 1, isActive : true}
    arr[i-1] = arr[i];
    // CHECK: memref.store %[[TEMP]], %arg0
    // SOUND-SAME: handshake.name = "[[STORE]]"
    // PRECISE-NOT: handshake.deps
    // PRECISE-SAME: {{$}}
  }
}
