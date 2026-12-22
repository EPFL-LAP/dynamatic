// RUN: exp-frequency-profiler %s --top-level-function=test 1 | FileCheck %s

// A conditional branch with the same block as both successors is one
// transition, also when it never occurs.

// CHECK:      srcBlock,dstBlock,numTransitions,is_backedge
// CHECK-NEXT: 0,2,1,0
// CHECK-NEXT: 0,1,0,0
// CHECK-NEXT: 1,2,0,0
// CHECK-NOT:  1,2
func.func @test(%arg0: i1) -> i32 {
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  cf.cond_br %arg0, ^bb2(%c1 : i32), ^bb1
^bb1:
  cf.cond_br %arg0, ^bb2(%c1 : i32), ^bb2(%c2 : i32)
^bb2(%0: i32):
  return %0 : i32
}
