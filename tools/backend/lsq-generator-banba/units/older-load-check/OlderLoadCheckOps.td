#ifndef BANBA_OLDER_LOAD_CHECK_OPS_TD
#define BANBA_OLDER_LOAD_CHECK_OPS_TD

def BanbaShared_OlderLoadCheckOp
    : ConfigParamUnit<"shared.older_load_check"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$st_q_issue,
      Int:$ld_q_is_allocated,
      ArrayInt:$store_is_older);
  let results = (outs
      I1:$no_older_ld);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "OlderLoadCheck:",
        "checks whether an allocated load is older",
        "than the store at the issue pointer of the store queue."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Int(stPointerWidth),          // st_q_issue
              t.Int(ldQDepth),                // ld_q_is_allocated
              t.Array(ldQDepth, stQDepth)};   // store_is_older
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      return {t.Int(1)};  // no_older_ld
    }
  }];
}

#endif // BANBA_OLDER_LOAD_CHECK_OPS_TD
