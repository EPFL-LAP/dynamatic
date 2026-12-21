#ifndef BANBA_LOAD_ISSUE_OPS_TD
#define BANBA_LOAD_ISSUE_OPS_TD

def BanbaShared_LoadIssueOp
    : ConfigParamUnit<"shared.load_issue"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      I1:$proven_no_raw_viols,
      I1:$ld_is_allocated,
      I1:$ld_addr_valid,
      Int:$port_idx_to_load,
      I1:$prevent_drop_fifo_empty,
      I1:$rd_req_ready,
      I1:$rd_resp_valid);
  let results = (outs
      I1:$ld_issue_transfer,
      I1:$rd_req_valid,
      Int:$rd_req_id);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "LoadIssue:",
        "issues the load at the head of the load queue",
        "to the memory, as a read request.",
        "A load can be issued only if:",
        "1) the load is known not to cause",
        "   a read-after-write (RAW) violation,",
        "2) there is no outstanding load,",
        "3) the prevent-drop FIFO is empty,",
        "4) the address of the load is valid,",
        "5) the load entry is allocated."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Clock(),               // clk
              t.Int(1),                // rst
              t.Int(1),                // proven_no_raw_viols
              t.Int(1),                // ld_is_allocated
              t.Int(1),                // ld_addr_valid
              t.Int(ldPortIdxWidth),   // port_idx_to_load
              t.Int(1),                // prevent_drop_fifo_empty
              t.Int(1),                // rd_req_ready
              t.Int(1)};               // rd_resp_valid
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Int(1),                // ld_issue_transfer
              t.Int(1),                // rd_req_valid
              t.Int(ldPortIdxWidth)};  // rd_req_id
    }
  }];
}

#endif // BANBA_LOAD_ISSUE_OPS_TD
