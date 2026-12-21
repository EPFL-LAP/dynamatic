#ifndef BANBA_DEPENDENCY_CHECK_OPS_TD
#define BANBA_DEPENDENCY_CHECK_OPS_TD

def BanbaShared_DependencyCheckOp
    : ConfigParamUnit<"shared.dependency_check"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$ld_q_is_allocated,
      Int:$ld_q_head,
      ArrayInt:$ld_q_port_idx,
      ArrayInt:$ld_port_addr,
      Int:$ld_port_addr_valid,
      Int:$st_q_is_allocated,
      Int:$st_q_addr_valid,
      ArrayInt:$st_q_addr,
      ArrayInt:$store_is_older);
  let results = (outs
      I1:$ld_issue_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "DependencyCheck:",
        "loads issue strictly in order via the head of the load queue;",
        "only the load at the head is address-checked against the stores."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Int(ldQDepth),                    // ld_q_is_allocated
              t.Int(ldPointerWidth),              // ld_q_head
              t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx
              t.Array(numLdPorts, addrWidth),     // ld_port_addr
              t.Int(numLdPorts),                  // ld_port_addr_valid
              t.Int(stQDepth),                    // st_q_is_allocated
              t.Int(stQDepth),                    // st_q_addr_valid
              t.Array(stQDepth, addrWidth),       // st_q_addr
              t.Array(ldQDepth, stQDepth)};       // store_is_older
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      return {t.Int(1)};  // ld_issue_valid
    }
  }];
}

#endif // BANBA_DEPENDENCY_CHECK_OPS_TD
