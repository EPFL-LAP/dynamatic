#ifndef BANBA_STORE_DATA_READY_OPS_TD
#define BANBA_STORE_DATA_READY_OPS_TD

def BanbaShared_StoreDataReadyOp
    : ConfigParamUnit<"shared.store_data_ready"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$port_idx_to_store,
      I1:$data_to_store_ready);
  let results = (outs
      Int:$st_port_data_ready);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "StoreDataReady:",
        "Bit i of st_port_data_ready is 1",
        "when data_to_store_ready is 1,",
        "and port_idx_to_store is i."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      return {t.Int(stPortIdxWidth),  // port_idx_to_store
              t.Int(1)};              // data_to_store_ready
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numStPorts = kernelConfig.getNumStPorts();
      return {t.Int(numStPorts)};  // st_port_data_ready
    }
  }];
}

#endif // BANBA_STORE_DATA_READY_OPS_TD
