#ifndef BANBA_GET_STORE_INFO_OPS_TD
#define BANBA_GET_STORE_INFO_OPS_TD

def BanbaShared_GetStoreInfoOp
    : ConfigParamUnit<"shared.get_store_info"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$st_q_issue,
      ArrayInt:$st_q_port_idx,
      Int:$st_q_is_allocated,
      Int:$st_q_addr_valid,
      ArrayInt:$st_q_addr,
      ArrayInt:$st_port_data,
      Int:$st_port_data_valid);
  let results = (outs
      Int:$port_idx_to_store,
      I1:$st_is_allocated,
      Int:$st_addr,
      I1:$st_addr_valid,
      Int:$st_data,
      I1:$data_to_store_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "GetStoreInfo:",
        "reads, from the store entry at the issue pointer of the store queue:",
        "- whether the store entry is allocated,",
        "- the address, and the valid of the address,",
        "- the store port index.",
        "The store port index then selects, from the store ports,",
        "the data of that store entry and the valid of that data."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      unsigned numStPorts = kernelConfig.getNumStPorts();
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      unsigned dataWidth = kernelConfig.getDataWidth();
      return {t.Int(stPointerWidth),              // st_q_issue
              t.Array(stQDepth, stPortIdxWidth),  // st_q_port_idx
              t.Int(stQDepth),                    // st_q_is_allocated
              t.Int(stQDepth),                    // st_q_addr_valid
              t.Array(stQDepth, addrWidth),       // st_q_addr
              t.Array(numStPorts, dataWidth),     // st_port_data
              t.Int(numStPorts)};                 // st_port_data_valid
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      unsigned dataWidth = kernelConfig.getDataWidth();
      return {t.Int(stPortIdxWidth),  // port_idx_to_store
              t.Int(1),               // st_is_allocated
              t.Int(addrWidth),       // st_addr
              t.Int(1),               // st_addr_valid
              t.Int(dataWidth),       // st_data
              t.Int(1)};              // data_to_store_valid
    }
  }];
}

#endif // BANBA_GET_STORE_INFO_OPS_TD
