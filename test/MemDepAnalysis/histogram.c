// RUN: %dynamatic-c-to-mlir | FileCheck %s

#include "dynamatic/Integration.h"
#include <stdlib.h>
#define N 256

// CHECK-LABEL: func.func @histogram(
void histogram(int feature[N], float weight[N], float hist[N]) {
  for (int i = 0; i < N; ++i) {
    int m = feature[i];
    float wt = weight[i];

    // CHECK: memref.load %arg2
    // CHECK-SAME: handshake.deps =
    // CHECK-SAME: {dstAccess : "[[STORE:[^"]+]]", loopDepth : [[#]], distance : [[#]], isActive : true}
    // CHECK-SAME: handshake.name = "[[LOAD:[^"]+]]"
    float x = hist[m];

    // CHECK: memref.store
    // CHECK-SAME: handshake.deps =
    // CHECK-SAME: {dstAccess : "[[LOAD]]", loopDepth : [[#]], distance : [[#]], isActive : true}
    // CHECK-SAME: handshake.name = "[[STORE]]"
    hist[m] = x + wt;
  }
}
