#ifndef BANBA_LOAD_ADDR_READY_OPS_TD
#define BANBA_LOAD_ADDR_READY_OPS_TD

def BanbaShared_LoadAddrReadyOp
    : ConfigParamUnit<"shared.load_addr_ready"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      I1:$ld_issue_transfer,
      Int:$port_idx_to_load);
  let results = (outs
      Int:$ld_port_addr_ready);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "LoadAddrReady:",
        "The ready of a load port is 1",
        "in the cycle that a load from that load port is issued."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Int(1),                // ld_issue_transfer
              t.Int(ldPortIdxWidth)};  // port_idx_to_load
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      return {t.Int(numLdPorts)};  // ld_port_addr_ready
    }
  }];
}

#endif // BANBA_LOAD_ADDR_READY_OPS_TD
