; RUN: %translate-llvm-to-std -o - | FileCheck %s

; COM: This test checks that a bitreverse wider than one bit is kept as an
; COM: intrinsic, which becomes a bitreverse unit

;--- test.ll

; CHECK: func.func @test(
; CHECK-SAME: %[[VAR0:.*]]: i8
define i8 @test(i8 %var0) {
  ; CHECK: %[[REVERSED:.*]] = llvm.intr.bitreverse(%[[VAR0]]) : (i8) -> i8
  ; CHECK: return %[[REVERSED]]
  %r = call i8 @llvm.bitreverse.i8(i8 %var0)
  ret i8 %r
}

declare i8 @llvm.bitreverse.i8(i8 noundef)

;--- test.c

#include <stdint.h>
uint8_t test(uint8_t var0);
