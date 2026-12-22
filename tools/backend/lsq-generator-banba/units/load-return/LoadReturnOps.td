#ifndef BANBA_LOAD_RETURN_OPS_TD
#define BANBA_LOAD_RETURN_OPS_TD

def BanbaShared_LoadReturnOp
    : ConfigParamUnit<"shared.load_return"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      I1:$rd_resp_valid,
      Int:$rd_resp_id,
      Int:$rd_resp_data,
      Int:$ld_port_data_ready);
  let results = (outs
      ArrayInt:$ld_port_data,
      Int:$ld_port_data_valid,
      I1:$prevent_drop_fifo_empty);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "LoadReturn:",
        "Each response goes to the load port that the load came from.",
        "If the load port is not ready,",
        "the response is stored in the prevent-drop FIFO."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      unsigned dataWidth = kernelConfig.getDataWidth();
      return {t.Clock(),               // clk
              t.Int(1),                // rst
              t.Int(1),                // rd_resp_valid
              t.Int(ldPortIdxWidth),   // rd_resp_id
              t.Int(dataWidth),        // rd_resp_data
              t.Int(numLdPorts)};      // ld_port_data_ready
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      unsigned dataWidth = kernelConfig.getDataWidth();
      return {t.Array(numLdPorts, dataWidth),  // ld_port_data
              t.Int(numLdPorts),               // ld_port_data_valid
              t.Int(1)};                       // prevent_drop_fifo_empty
    }
  }];
}

#endif // BANBA_LOAD_RETURN_OPS_TD
