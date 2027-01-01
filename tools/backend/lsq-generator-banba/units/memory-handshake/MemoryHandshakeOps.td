#ifndef BANBA_MEMORY_HANDSHAKE_OPS_TD
#define BANBA_MEMORY_HANDSHAKE_OPS_TD

def Banba_BramHandshakeOp : ConfigParamUnit<"bram_handshake"> {
  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      I1:$rd_req_valid,
      Int:$rd_req_id,
      I1:$wr_req_valid);
  let results = (outs
      I1:$rd_req_ready,
      I1:$rd_resp_valid,
      Int:$rd_resp_id,
      I1:$wr_req_ready,
      I1:$wr_resp_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "BramHandshake:",
        "A BRAM has no handshaking.",
        "BramHandshake gives the LSQ the ready of each request,",
        "and the valid and the id of each response.",
        "- A BRAM accepts a request in each cycle,",
        "  so rd_req_ready and wr_req_ready are always 1.",
        "- A BRAM answers a request in the next cycle,",
        "  so each response signal is the request signal of the previous cycle:",
        "  - rd_resp_valid is rd_req_valid of the previous cycle.",
        "  - rd_resp_id is rd_req_id of the previous cycle.",
        "  - wr_resp_valid is wr_req_valid of the previous cycle."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Clock(),              // clk
              t.Int(1),               // rst
              t.Int(1),               // rd_req_valid
              t.Int(ldPortIdxWidth),  // rd_req_id
              t.Int(1)};              // wr_req_valid
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Int(1),               // rd_req_ready
              t.Int(1),               // rd_resp_valid
              t.Int(ldPortIdxWidth),  // rd_resp_id
              t.Int(1),               // wr_req_ready
              t.Int(1)};              // wr_resp_valid
    }
  }];
}

def Banba_McHandshakeOp : ConfigParamUnit<"mc_handshake"> {
  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$rd_req_id,
      I1:$wr_req_valid,
      I1:$wr_req_addr_ready,
      I1:$wr_req_data_ready);
  let results = (outs
      Int:$rd_resp_id,
      I1:$wr_req_ready,
      I1:$wr_resp_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "McHandshake:",
        "A memory controller has no read request id, no read response id,",
        "no write request id, and no write response.",
        "A memory controller takes the address and the data",
        "of a write request on two separate channels.",
        "McHandshake gives the LSQ the read response id,",
        "the write request ready and the write response valid.",
        "- rd_resp_id is rd_req_id of the previous cycle.",
        "- wr_req_ready is 1 when wr_req_addr_ready",
        "  and wr_req_data_ready are both 1.",
        "- wr_resp_valid is 1 in the cycle after a write request is accepted:",
        "  wr_req_valid and wr_req_ready were both 1 in the previous cycle."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Clock(),              // clk
              t.Int(1),               // rst
              t.Int(ldPortIdxWidth),  // rd_req_id
              t.Int(1),               // wr_req_valid
              t.Int(1),               // wr_req_addr_ready
              t.Int(1)};              // wr_req_data_ready
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      return {t.Int(ldPortIdxWidth),  // rd_resp_id
              t.Int(1),               // wr_req_ready
              t.Int(1)};              // wr_resp_valid
    }
  }];
}

#endif // BANBA_MEMORY_HANDSHAKE_OPS_TD
