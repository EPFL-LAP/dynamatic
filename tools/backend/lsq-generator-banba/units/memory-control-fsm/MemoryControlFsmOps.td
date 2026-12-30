#ifndef BANBA_MEMORY_CONTROL_FSM_OPS_TD
#define BANBA_MEMORY_CONTROL_FSM_OPS_TD

def Banba_MemoryControlFsmOp : ConfigParamUnit<"memory_control_fsm"> {
  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$group_init_valid,
      I1:$mem_start_valid,
      I1:$ctrl_end_valid,
      I1:$mem_end_ready,
      I1:$lsq_empty);
  let results = (outs
      I1:$mem_start_ready,
      I1:$ctrl_end_ready,
      I1:$mem_end_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "MemoryControlFsm:",
        "drives the mem_start, ctrl_end and mem_end handshakes."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      return {t.Clock(),         // clk
              t.Int(1),          // rst
              t.Int(numGroups),  // group_init_valid
              t.Int(1),          // mem_start_valid
              t.Int(1),          // ctrl_end_valid
              t.Int(1),          // mem_end_ready
              t.Int(1)};         // lsq_empty
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      return {t.Int(1),   // mem_start_ready
              t.Int(1),   // ctrl_end_ready
              t.Int(1)};  // mem_end_valid
    }
  }];
}

#endif // BANBA_MEMORY_CONTROL_FSM_OPS_TD
