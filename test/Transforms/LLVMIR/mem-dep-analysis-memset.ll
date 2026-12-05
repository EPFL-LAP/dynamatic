; RUN: not --crash opt -S -load-pass-plugin "%shlibdir/MemDepAnalysis.so" -passes="mem-dep-analysis" -polly-process-unprofitable %s 2>&1 | FileCheck %s

; The analysis rejects a memset in a kernel, as it would not give it any
; dependency. A memset in the test bench ("main") is accepted.

; CHECK-NOT: Unsupported instruction in function 'main'
define i32 @main() {
entry:
  %a = alloca [8 x i8], align 1
  call void @llvm.memset.p0.i64(ptr align 1 %a, i8 0, i64 8, i1 false)
  ret i32 0
}

; CHECK: Unsupported instruction in function 'test': call void @llvm.memset.p0.i64(ptr align 1 %a, i8 79, i64 8, i1 false)
; CHECK: memory dependency analysis does not support memory intrinsics
define i8 @test(ptr %a) {
entry:
  call void @llvm.memset.p0.i64(ptr align 1 %a, i8 79, i64 8, i1 false)
  %addr = getelementptr inbounds i8, ptr %a, i64 1
  %val = load i8, ptr %addr, align 1
  ret i8 %val
}

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
