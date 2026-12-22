; RUN: not --crash opt -S -load-pass-plugin "%shlibdir/MemDepAnalysis.so" -passes="mem-dep-analysis" -polly-process-unprofitable %s 2>&1 | FileCheck %s

; The analysis rejects a memcpy in a kernel, as it would not give it any
; dependency.

; CHECK: Unsupported instruction in function 'test': call void @llvm.memcpy.p0.p0.i64(ptr align 1 %a, ptr align 1 %b, i64 8, i1 false)
; CHECK: memory dependency analysis does not support memory intrinsics
define i8 @test(ptr %a, ptr %b) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %a, ptr align 1 %b, i64 8, i1 false)
  %addr = getelementptr inbounds i8, ptr %a, i64 1
  %val = load i8, ptr %addr, align 1
  ret i8 %val
}

declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
