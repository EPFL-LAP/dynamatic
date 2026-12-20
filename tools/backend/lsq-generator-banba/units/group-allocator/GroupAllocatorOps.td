#ifndef BANBA_GROUP_ALLOCATOR_OPS_TD
#define BANBA_GROUP_ALLOCATOR_OPS_TD

def BanbaShared_GroupAllocatorOp
    : Op<Banba_Dialect, "shared.group_allocator",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "The group allocator of an LSQ with shared queues";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      ArrayI1:$group_init_valid,
      Int:$ld_q_tail,
      Int:$ld_q_head,
      I1:$ld_q_empty,
      Int:$st_q_tail,
      Int:$st_q_head,
      I1:$st_q_empty);
  let results = (outs
      ArrayI1:$group_init_ready,
      ArrayI1:$ld_q_allocating,
      Int:$num_loads,
      ArrayI1:$st_q_allocating,
      Int:$num_stores,
      ArrayInt:$ga_ls_order,
      ArrayInt:$ld_q_port_idx,
      ArrayInt:$st_q_port_idx);

  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Clock(),              // clk
              t.Int(1),               // rst
              t.Array(numGroups, 1),  // group_init_valid
              t.Int(ldPointerWidth),  // ld_q_tail
              t.Int(ldPointerWidth),  // ld_q_head
              t.Int(1),               // ld_q_empty
              t.Int(stPointerWidth),  // st_q_tail
              t.Int(stPointerWidth),  // st_q_head
              t.Int(1)};              // st_q_empty
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned numLoadsWidth = archConfig.getNumLoadsWidth();
      unsigned numStoresWidth = archConfig.getNumStoresWidth();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      return {t.Array(numGroups, 1),              // group_init_ready
              t.Array(ldQDepth, 1),               // ld_q_allocating
              t.Int(numLoadsWidth),               // num_loads
              t.Array(stQDepth, 1),               // st_q_allocating
              t.Int(numStoresWidth),              // num_stores
              t.Array(ldQDepth, stQDepth),        // ga_ls_order
              t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx
              t.Array(stQDepth, stPortIdxWidth)}; // st_q_port_idx
    }
  }];
}

#endif // BANBA_GROUP_ALLOCATOR_OPS_TD
