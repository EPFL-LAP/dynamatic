#ifndef BANBA_STORE_QUEUE_OPS_TD
#define BANBA_STORE_QUEUE_OPS_TD

def BanbaShared_StoreQueueOp : ConfigParamUnit<"shared.store_queue"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$st_q_allocating,
      Int:$num_stores,
      ArrayInt:$st_q_port_idx_ga,
      Int:$st_q_addr_wen,
      ArrayInt:$st_q_addr_in,
      I1:$st_issue_transfer,
      I1:$wr_resp_valid,
      Int:$st_q_deallocating);
  let results = (outs
      Int:$st_q_is_allocated,
      Int:$st_q_head,
      Int:$st_q_head_one_hot,
      Int:$st_q_tail,
      Int:$st_q_issue,
      I1:$no_store_to_issue,
      I1:$st_q_empty,
      Int:$st_q_addr_valid,
      ArrayInt:$st_q_addr,
      ArrayInt:$st_q_port_idx);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Store Queue:",
        "An entry stores its address, and no data.",
        "- st_q_is_allocated has one bit for each entry.",
        "  An entry becomes allocated when its bit of st_q_allocating is 1,",
        "  and stops being allocated when its bit of st_q_deallocating is 1.",
        "- st_q_tail is the entry that the next store is allocated to.",
        "  st_q_tail advances by num_stores when a group is allocated.",
        "- st_q_issue is the oldest store that is not yet sent to the memory.",
        "  st_q_issue advances by one when st_issue_transfer is 1.",
        "- no_store_to_issue is 1 when each allocated store",
        "  is already sent to the memory.",
        "- st_q_head is the oldest store that has no write response yet.",
        "  st_q_head advances by one when wr_resp_valid is 1.",
        "- st_q_addr is the address of each entry, stored from the store port.",
        "  st_q_addr_valid has one bit for each entry,",
        "  which is 1 when the address of the entry has arrived.",
        "- st_q_port_idx is the index of the store port of each entry,",
        "  stored from the group allocator when the entry is allocated."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned numStoresWidth = archConfig.getNumStoresWidth();
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Clock(),                          // clk
              t.Int(1),                           // rst
              t.Int(stQDepth),                    // st_q_allocating
              t.Int(numStoresWidth),              // num_stores
              t.Array(stQDepth, stPortIdxWidth),  // st_q_port_idx_ga
              t.Int(stQDepth),                    // st_q_addr_wen
              t.Array(stQDepth, addrWidth),       // st_q_addr_in
              t.Int(1),                           // st_issue_transfer
              t.Int(1),                           // wr_resp_valid
              t.Int(stQDepth)};                   // st_q_deallocating
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Int(stQDepth),                    // st_q_is_allocated
              t.Int(stPointerWidth),              // st_q_head
              t.Int(stQDepth),                    // st_q_head_one_hot
              t.Int(stPointerWidth),              // st_q_tail
              t.Int(stPointerWidth),              // st_q_issue
              t.Int(1),                           // no_store_to_issue
              t.Int(1),                           // st_q_empty
              t.Int(stQDepth),                    // st_q_addr_valid
              t.Array(stQDepth, addrWidth),       // st_q_addr
              t.Array(stQDepth, stPortIdxWidth)}; // st_q_port_idx
    }
  }];
}

#endif // BANBA_STORE_QUEUE_OPS_TD
