#ifndef BANBA_GROUP_ALLOCATOR_OPS_TD
#define BANBA_GROUP_ALLOCATOR_OPS_TD

def BanbaShared_GroupAllocatorOp : ConfigParamUnit<"shared.group_allocator"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$group_init_valid,
      Int:$ld_q_tail,
      Int:$ld_q_head,
      I1:$ld_q_empty,
      Int:$st_q_tail,
      Int:$st_q_head,
      I1:$st_q_empty);
  let results = (outs
      Int:$group_init_ready,
      Int:$ld_q_allocating,
      Int:$num_loads,
      Int:$st_q_allocating,
      Int:$num_stores,
      ArrayInt:$store_is_older_ga,
      ArrayInt:$ld_q_port_idx,
      ArrayInt:$st_q_port_idx);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Group Allocator:",
        "manages entry allocation for the Load-Store Queue (LSQ).",
        "",
        "Dynamatic's circuits have no encoding of program order,",
        "and so the group allocator unit of the LSQ has the",
        "program order of memory accesses in each basic block",
        "stored in Read-Only Memory (ROM).",
        "",
        "Each group corresponds to a basic block,",
        "and so the allocation of a group is the allocation",
        "of one queue entry per memory access",
        "in that basic block,",
        "and the updating of the order matrix to contain",
        "the order of those accesses,",
        "based on the order stored in ROM.",
        "",
        "Sub-components:",
        "",
        "1. Free Entry Calculation:",
        "   the number of free entries in each queue,",
        "   from its head and tail pointers,",
        "",
        "2. Ready Generation:",
        "   checks if there is sufficient space in the queues",
        "   to allocate a group",
        "",
        "3. Port Index Generation:",
        "   drives the port index inputs of both queues",
        "   so that the newly allocated queue entries",
        "   know which port they belong to",
        "",
        "4. Order Matrix Generation:",
        "   Generates a partial order matrix",
        "   representing only the newly allocated group,",
        "   already shifted based on the queue pointers",
        "   so it can be easily combined",
        "   with the current order matrix",
        "",
        "5. Number of Loads and Stores Generation:",
        "   Shallow wrapper that reads the number",
        "   of loads and stores of the group being allocated",
        "   from ROM",
        "",
        "6. Allocating Generation:",
        "   Drives the per-entry allocating input of each queue"};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Clock(),              // clk
              t.Int(1),               // rst
              t.Int(numGroups),       // group_init_valid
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
      return {t.Int(numGroups),                   // group_init_ready
              t.Int(ldQDepth),                    // ld_q_allocating
              t.Int(numLoadsWidth),               // num_loads
              t.Int(stQDepth),                    // st_q_allocating
              t.Int(numStoresWidth),              // num_stores
              t.Array(ldQDepth, stQDepth),        // store_is_older_ga
              t.Array(ldQDepth, ldPortIdxWidth),  // ld_q_port_idx
              t.Array(stQDepth, stPortIdxWidth)}; // st_q_port_idx
    }
  }];
}

def BanbaShared_FreeEntryCalcOp : ConfigParamUnit<"shared.free_entry_calc"> {
  let cppNamespace = "::banba::shared";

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

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Free Entry Calculation:",
        "Calculates the number of free entries in each queue,",
        "by cyclic subtraction (WrapSub) of the head and tail pointers.",
        "The subtraction is ambiguous when head == tail (empty or full).",
        "We use a mux on the queue's empty flag to resolve it,",
        "outputting the maximum queue size when empty",
        "and the WrapSub result otherwise."};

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

def BanbaShared_ReadyGenOp : ConfigParamUnit<"shared.ready_gen"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$ld_num_free_entries,
      Int:$st_num_free_entries);
  let results = (outs
      Int:$group_init_ready);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Ready Signal Generation:",
        "for each group, compare the available space in each queue",
        "to the space required to allocate that group.",
        "A group is ready only if there is enough space",
        "for both its loads and its stores."};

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
      return {t.Int(numGroups)};  // group_init_ready
    }
  }];
}

def BanbaShared_PortIdxGenOp : ConfigParamUnit<"shared.port_idx_gen"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$group_allocate,
      Int:$ld_q_tail,
      Int:$st_q_tail);
  let results = (outs
      ArrayInt:$ld_q_port_idx,
      ArrayInt:$st_q_port_idx);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Port Index Generation:",
        "ROM-lookup the source port of each entry",
        "of the allocating group,",
        "then CyclicLeftShift by each queue's tail to align it."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Int(numGroups),       // group_allocate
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

def BanbaShared_OrderMatrixGenOp : ConfigParamUnit<"shared.order_matrix_gen"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$group_allocate,
      Int:$ld_q_tail,
      Int:$st_q_tail);
  let results = (outs
      ArrayInt:$store_is_older_ga);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Order Matrix Generation:",
        "for the allocating group,",
        "ROM-lookup which stores come before each load,",
        "first builds an un-shifted partial load-store order matrix,",
        "then CyclicLeftShift it twice, by st_q_tail and ld_q_tail,",
        "to match the partial order matrix with the LSQ's main order matrix."};

    static constexpr StringRef ZeroModComment[] = {
        "Order Matrix Generation:",
        "no load of any group has a store before it in its group,",
        "so the partial order matrix is zero."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      unsigned ldPointerWidth = archConfig.getLdPointerWidth();
      unsigned stPointerWidth = archConfig.getStPointerWidth();
      return {t.Int(numGroups),       // group_allocate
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
    : ConfigParamUnit<"shared.num_loads_stores_gen"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$group_allocate);
  let results = (outs
      Int:$num_loads,
      Int:$num_stores);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Number of Loads and Stores Generation:",
        "for the allocating group,",
        "ROM-lookup the number of loads and the number of stores."};

    static constexpr StringRef SingleGroupModComment[] = {
        "Number of Loads and Stores Generation:",
        "there is a single group, so each number is the number of that group",
        "when the group is allocating, and zero otherwise."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      return {t.Int(numGroups)};  // group_allocate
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

def BanbaShared_AllocatingGenOp : ConfigParamUnit<"shared.allocating_gen"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      Int:$num_loads,
      Int:$num_stores,
      Int:$ld_q_tail,
      Int:$st_q_tail);
  let results = (outs
      Int:$ld_q_allocating,
      Int:$st_q_allocating);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Allocating:",
        "the per-entry allocation masks for both queues.",
        "For each queue, create an unshifted bitmask,",
        "then CyclicLeftShift it by the queue tail pointer",
        "to rotate the block of 1s to start at the tail position."};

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
      return {t.Int(ldQDepth),   // ld_q_allocating
              t.Int(stQDepth)};  // st_q_allocating
    }
  }];
}

def BanbaShared_GaFifoOp : ConfigParamUnit<"shared.ga_fifo"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$group_init_valid,
      Int:$group_allocate);
  let results = (outs
      Int:$group_init_ready,
      Int:$buffered_group_init_valid);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Group Allocator FIFO:",
        "stores group allocation tokens,",
        "represented as a one-hot encoding of the group to allocate.",
        "",
        "A group can only allocate when the load queue has space",
        "for the loads of the group,",
        "and the store queue has space for the stores of the group.",
        "The FIFO (FifoBreakR) allows the LSQ to accept",
        "a group allocation token while the group cannot yet allocate.",
        "The token leaves the FIFO once the group can eventually",
        "allocate into the load and store queues."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      return {t.Clock(),          // clk
              t.Int(1),           // rst
              t.Int(numGroups),   // group_init_valid
              t.Int(numGroups)};  // group_allocate
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned numGroups = kernelConfig.getNumGroups();
      return {t.Int(numGroups),   // group_init_ready
              t.Int(numGroups)};  // buffered_group_init_valid
    }
  }];
}

#endif // BANBA_GROUP_ALLOCATOR_OPS_TD
