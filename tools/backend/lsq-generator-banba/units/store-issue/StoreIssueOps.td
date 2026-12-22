#ifndef BANBA_STORE_ISSUE_OPS_TD
#define BANBA_STORE_ISSUE_OPS_TD

def BanbaShared_StoreIssueOp
    : ConfigParamUnit<"shared.store_issue"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      I1:$st_is_allocated,
      I1:$st_addr_valid,
      I1:$data_to_store_valid,
      I1:$no_older_ld,
      Int:$st_addr,
      I1:$ld_outstanding,
      Int:$outstanding_ld_addr,
      I1:$no_store_to_issue,
      I1:$wr_req_ready);
  let results = (outs
      I1:$st_issue_transfer,
      I1:$data_to_store_ready,
      I1:$wr_req_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "StoreIssue:",
        "issues the store at the issue pointer of the store queue",
        "to the memory, as a write request.",
        "A store can be issued only if:",
        "1) the store entry is allocated,",
        "2) the address of the store is valid,",
        "3) the data of the store is valid,",
        "4) no allocated load is older than the store,",
        "5) the outstanding load does not have the address of the store,",
        "6) the store entry has not already been issued."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Int(1),           // st_is_allocated
              t.Int(1),           // st_addr_valid
              t.Int(1),           // data_to_store_valid
              t.Int(1),           // no_older_ld
              t.Int(addrWidth),   // st_addr
              t.Int(1),           // ld_outstanding
              t.Int(addrWidth),   // outstanding_ld_addr
              t.Int(1),           // no_store_to_issue
              t.Int(1)};          // wr_req_ready
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      return {t.Int(1),   // st_issue_transfer
              t.Int(1),   // data_to_store_ready
              t.Int(1)};  // wr_req_valid
    }
  }];
}

#endif // BANBA_STORE_ISSUE_OPS_TD
