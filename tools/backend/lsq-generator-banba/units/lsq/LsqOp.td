#ifndef BANBA_LSQ_OP_TD
#define BANBA_LSQ_OP_TD

def Banba_LsqOp : Op<Banba_Dialect, "lsq",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let summary = "An LSQ";

  let arguments = (ins
      BanbaConfig_ArchConfigAttr:$arch,
      BanbaConfig_KernelConfigAttr:$kernel,
      ClockType:$clk,
      I1:$rst,
      // From the circuit
      ArrayI1:$group_init_valid,
      ArrayInt:$ld_port_addr,
      ArrayI1:$ld_port_addr_valid,
      ArrayI1:$ld_port_data_ready,
      ArrayInt:$st_port_addr,
      ArrayI1:$st_port_addr_valid,
      ArrayInt:$st_port_data,
      ArrayI1:$st_port_data_valid,
      // From the memory
      I1:$rd_req_ready,
      I1:$rd_resp_valid,
      Int:$rd_resp_id,
      Int:$rd_resp_data,
      I1:$wr_req_ready,
      I1:$wr_resp_valid,
      Int:$wr_resp_id);
  let results = (outs
      // To the circuit
      ArrayI1:$group_init_ready,
      ArrayI1:$ld_port_addr_ready,
      ArrayInt:$ld_port_data,
      ArrayI1:$ld_port_data_valid,
      ArrayI1:$st_port_addr_ready,
      ArrayI1:$st_port_data_ready,
      // To the memory
      I1:$rd_req_valid,
      Int:$rd_req_id,
      Int:$rd_req_addr,
      I1:$rd_resp_ready,
      I1:$wr_req_valid,
      Int:$wr_req_id,
      Int:$wr_req_addr,
      Int:$wr_req_data,
      I1:$wr_resp_ready,
      I1:$empty);

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat =
      "`arch` `=` $arch `,` `kernel` `=` $kernel `(` operands `)` attr-dict "
      "`:` functional-type(operands, results) $body";

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      unsigned numStPorts = kernelConfig.getNumStPorts();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      unsigned dataWidth = kernelConfig.getDataWidth();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      return {t.Clock(),                       // clk
              t.Int(1),                        // rst
              t.Array(numGroups, 1),           // group_init_valid
              t.Array(numLdPorts, addrWidth),  // ld_port_addr
              t.Array(numLdPorts, 1),          // ld_port_addr_valid
              t.Array(numLdPorts, 1),          // ld_port_data_ready
              t.Array(numStPorts, addrWidth),  // st_port_addr
              t.Array(numStPorts, 1),          // st_port_addr_valid
              t.Array(numStPorts, dataWidth),  // st_port_data
              t.Array(numStPorts, 1),          // st_port_data_valid
              t.Int(1),                        // rd_req_ready
              t.Int(1),                        // rd_resp_valid
              t.Int(ldPointerWidth),           // rd_resp_id
              t.Int(dataWidth),                // rd_resp_data
              t.Int(1),                        // wr_req_ready
              t.Int(1),                        // wr_resp_valid
              t.Int(ldPointerWidth)};          // wr_resp_id
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned numLdPorts = kernelConfig.getNumLdPorts();
      unsigned numStPorts = kernelConfig.getNumStPorts();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      unsigned dataWidth = kernelConfig.getDataWidth();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      return {t.Array(numGroups, 1),           // group_init_ready
              t.Array(numLdPorts, 1),          // ld_port_addr_ready
              t.Array(numLdPorts, dataWidth),  // ld_port_data
              t.Array(numLdPorts, 1),          // ld_port_data_valid
              t.Array(numStPorts, 1),          // st_port_addr_ready
              t.Array(numStPorts, 1),          // st_port_data_ready
              t.Int(1),                        // rd_req_valid
              t.Int(ldPointerWidth),           // rd_req_id
              t.Int(addrWidth),                // rd_req_addr
              t.Int(1),                        // rd_resp_ready
              t.Int(1),                        // wr_req_valid
              t.Int(ldPointerWidth),           // wr_req_id
              t.Int(addrWidth),                // wr_req_addr
              t.Int(dataWidth),                // wr_req_data
              t.Int(1),                        // wr_resp_ready
              t.Int(1)};                       // empty
    }
  }];
}

#endif // BANBA_LSQ_OP_TD
