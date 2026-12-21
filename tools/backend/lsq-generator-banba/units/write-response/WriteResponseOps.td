#ifndef BANBA_WRITE_RESPONSE_OPS_TD
#define BANBA_WRITE_RESPONSE_OPS_TD

def BanbaShared_WriteResponseOp
    : ConfigParamUnit<"shared.write_response"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      I1:$wr_resp_valid,
      Int:$st_q_head_one_hot);
  let results = (outs
      Int:$st_q_deallocating,
      I1:$wr_resp_ready);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "WriteResponse:",
        "on a write response, deallocate the store entry",
        "at the head of the store queue."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      return {t.Int(1),          // wr_resp_valid
              t.Int(stQDepth)};  // st_q_head_one_hot
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      return {t.Int(stQDepth),  // st_q_deallocating
              t.Int(1)};        // wr_resp_ready
    }
  }];
}

#endif // BANBA_WRITE_RESPONSE_OPS_TD
