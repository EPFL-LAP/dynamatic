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
      ArrayInt:$store_is_older_ga,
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
              t.Array(ldQDepth, stQDepth),        // store_is_older_ga
              t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx
              t.Array(stQDepth, stPortIdxWidth)}; // st_q_port_idx
    }
  }];
}

def BanbaShared_FreeEntryCalcOp
    : Op<Banba_Dialect, "shared.free_entry_calc",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "Calculates the number of free entries in each queue";

  let arguments = (ins
      Int:$ld_q_head,
      Int:$ld_q_tail,
      Int:$st_q_head,
      Int:$st_q_tail,
      I1:$ld_q_empty,
      I1:$st_q_empty);
  let results = (outs
      Int:$ld_num_free_entries,
      Int:$st_num_free_entries);

  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Int(ldPointerWidth),  // ld_q_head
              t.Int(ldPointerWidth),  // ld_q_tail
              t.Int(stPointerWidth),  // st_q_head
              t.Int(stPointerWidth),  // st_q_tail
              t.Int(1),               // ld_q_empty
              t.Int(1)};              // st_q_empty
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldNumFreeEntriesWidth = archConfig.getNumLoadsWidth();
      unsigned stNumFreeEntriesWidth = archConfig.getNumStoresWidth();
      return {t.Int(ldNumFreeEntriesWidth),   // ld_num_free_entries
              t.Int(stNumFreeEntriesWidth)};  // st_num_free_entries
    }
  }];
}

def BanbaShared_ReadyGenOp
    : Op<Banba_Dialect, "shared.ready_gen",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "Checks, for each group, if both queues have enough free entries";

  let arguments = (ins
      Int:$ld_num_free_entries,
      Int:$st_num_free_entries);
  let results = (outs
      ArrayI1:$group_init_ready);

  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldNumFreeEntriesWidth = archConfig.getNumLoadsWidth();
      unsigned stNumFreeEntriesWidth = archConfig.getNumStoresWidth();
      return {t.Int(ldNumFreeEntriesWidth),   // ld_num_free_entries
              t.Int(stNumFreeEntriesWidth)};  // st_num_free_entries
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      return {t.Array(numGroups, 1)};  // group_init_ready
    }
  }];
}

def BanbaShared_PortIdxGenOp
    : Op<Banba_Dialect, "shared.port_idx_gen",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "Generates the port index of each newly allocated queue entry";

  let arguments = (ins
      ArrayI1:$group_allocate,
      Int:$ld_q_tail,
      Int:$st_q_tail);
  let results = (outs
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
      return {t.Array(numGroups, 1),  // group_allocate
              t.Int(ldPointerWidth),  // ld_q_tail
              t.Int(stPointerWidth)}; // st_q_tail
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned ldPortIdxWidth = kernelConfig.getLdPortIdxWidth();
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      return {t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx
              t.Array(stQDepth, stPortIdxWidth)}; // st_q_port_idx
    }
  }];
}

def BanbaShared_OrderMatrixGenOp
    : Op<Banba_Dialect, "shared.order_matrix_gen",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "Generates the order matrix of the newly allocated group";

  let arguments = (ins
      ArrayI1:$group_allocate,
      Int:$ld_q_tail,
      Int:$st_q_tail);
  let results = (outs
      ArrayInt:$store_is_older_ga);

  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Array(numGroups, 1),  // group_allocate
              t.Int(ldPointerWidth),  // ld_q_tail
              t.Int(stPointerWidth)}; // st_q_tail
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      return {t.Array(ldQDepth, stQDepth)};  // store_is_older_ga
    }
  }];
}

def BanbaShared_NumLoadsStoresGenOp
    : Op<Banba_Dialect, "shared.num_loads_stores_gen",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "Outputs the number of loads and stores of the allocating group";

  let arguments = (ins
      ArrayI1:$group_allocate);
  let results = (outs
      Int:$num_loads,
      Int:$num_stores);

  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      return {t.Array(numGroups, 1)};  // group_allocate
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numLoadsWidth = archConfig.getNumLoadsWidth();
      unsigned numStoresWidth = archConfig.getNumStoresWidth();
      return {t.Int(numLoadsWidth),    // num_loads
              t.Int(numStoresWidth)};  // num_stores
    }
  }];
}

def BanbaShared_AllocatingGenOp
    : Op<Banba_Dialect, "shared.allocating_gen",
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>]> {
  let cppNamespace = "::banba::shared";

  let summary = "Generates which entries of each queue are allocating";

  let arguments = (ins
      Int:$num_loads,
      Int:$num_stores,
      Int:$ld_q_tail,
      Int:$st_q_tail);
  let results = (outs
      ArrayI1:$ld_q_allocating,
      ArrayI1:$st_q_allocating);

  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numLoadsWidth = archConfig.getNumLoadsWidth();
      unsigned numStoresWidth = archConfig.getNumStoresWidth();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Int(numLoadsWidth),   // num_loads
              t.Int(numStoresWidth),  // num_stores
              t.Int(ldPointerWidth),  // ld_q_tail
              t.Int(stPointerWidth)}; // st_q_tail
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      return {t.Array(ldQDepth, 1),   // ld_q_allocating
              t.Array(stQDepth, 1)};  // st_q_allocating
    }
  }];
}

#endif // BANBA_GROUP_ALLOCATOR_OPS_TD
