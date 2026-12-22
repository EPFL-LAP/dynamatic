#ifndef BANBA_GET_LOAD_INFO_OPS_TD
#define BANBA_GET_LOAD_INFO_OPS_TD

def BanbaShared_GetLoadInfoOp
    : ConfigParamUnit<"shared.get_load_info"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$ld_q_head,
      Int:$ld_q_is_allocated,
      ArrayInt:$ld_q_port_idx,
      ArrayInt:$ld_port_addr,
      Int:$ld_port_addr_valid);
  let results = (outs
      Int:$port_idx_to_load,
      I1:$ld_is_allocated,
      Int:$ld_addr,
      I1:$ld_addr_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "GetLoadInfo:",
        "reads the load port index",
        "of the load entry at the head of the load queue.",
        "The load port index then selects, from the load ports,",
        "the address of that load entry and the valid of that address.",
        "The outputs are the load port index, the address,",
        "the valid of that address,",
        "and whether that load entry is allocated."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Int(ldPointerWidth),              // ld_q_head
              t.Int(ldQDepth),                    // ld_q_is_allocated
              t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx
              t.Array(numLdPorts, addrWidth),     // ld_port_addr
              t.Int(numLdPorts)};                 // ld_port_addr_valid
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Int(ldPortIdxWidth),  // port_idx_to_load
              t.Int(1),               // ld_is_allocated
              t.Int(addrWidth),       // ld_addr
              t.Int(1)};              // ld_addr_valid
    }
  }];
}

#endif // BANBA_GET_LOAD_INFO_OPS_TD
