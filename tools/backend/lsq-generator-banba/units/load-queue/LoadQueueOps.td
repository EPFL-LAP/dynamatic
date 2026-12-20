#ifndef BANBA_LOAD_QUEUE_OPS_TD
#define BANBA_LOAD_QUEUE_OPS_TD

def BanbaShared_LoadQueueOp : ConfigParamUnit<"shared.load_queue"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$ld_q_allocating,
      Int:$num_loads,
      ArrayInt:$ld_q_port_idx_ga,
      I1:$ld_q_issue_en,
      Int:$ld_q_deallocating);
  let results = (outs
      Int:$ld_q_is_allocated,
      Int:$ld_q_head,
      Int:$ld_q_head_one_hot,
      Int:$ld_q_tail,
      I1:$ld_q_empty,
      ArrayInt:$ld_q_port_idx);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Load Queue:",
        "An entry stores no address and no data.",
        "A load issues only when it is at the head, so loads issue in order.",
        "- ld_q_is_allocated has one bit for each entry.",
        "  An entry becomes allocated when its bit of ld_q_allocating is 1,",
        "  and stops being allocated when its bit of ld_q_deallocating is 1.",
        "- ld_q_tail is the entry that the next load is allocated to.",
        "  ld_q_tail advances by num_loads when a group is allocated.",
        "- ld_q_head is the oldest load that has not yet issued.",
        "  ld_q_head advances by one when ld_q_issue_en is 1.",
        "- ld_q_port_idx is the load port of each entry,",
        "  stored from the group allocator when the entry is allocated."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned numLoadsWidth = archConfig.getNumLoadsWidth();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Clock(),                          // clk
              t.Int(1),                           // rst
              t.Int(ldQDepth),                    // ld_q_allocating
              t.Int(numLoadsWidth),               // num_loads
              t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx_ga
              t.Int(1),                           // ld_q_issue_en
              t.Int(ldQDepth)};                   // ld_q_deallocating
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Int(ldQDepth),                    // ld_q_is_allocated
              t.Int(ldPointerWidth),              // ld_q_head
              t.Int(ldQDepth),                    // ld_q_head_one_hot
              t.Int(ldPointerWidth),              // ld_q_tail
              t.Int(1),                           // ld_q_empty
              t.Array(ldQDepth, ldPortIdxWidth)}; // ld_q_port_idx
    }
  }];
}

#endif // BANBA_LOAD_QUEUE_OPS_TD
