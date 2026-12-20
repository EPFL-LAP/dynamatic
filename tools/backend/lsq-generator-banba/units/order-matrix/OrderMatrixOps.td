#ifndef BANBA_ORDER_MATRIX_OPS_TD
#define BANBA_ORDER_MATRIX_OPS_TD

def BanbaShared_OrderMatrixOp : ConfigParamUnit<"shared.order_matrix"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$ld_q_allocating,
      ArrayInt:$store_is_older_ga,
      Int:$st_q_is_allocated,
      Int:$st_q_deallocating);
  let results = (outs
      ArrayInt:$store_is_older);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Order matrix:",
        "when a load entry is allocated, its corresponding row",
        "in the matrix is updated to encode its relative order",
        "to entries in the store queue.",
        "When a store entry is deallocated,",
        "its corresponding column is cleared,",
        "as the entry will be after all previously allocated loads",
        "when it is reallocated."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      return {t.Clock(),                    // clk
              t.Int(1),                     // rst
              t.Int(ldQDepth),              // ld_q_allocating
              t.Array(ldQDepth, stQDepth),  // store_is_older_ga
              t.Int(stQDepth),              // st_q_is_allocated
              t.Int(stQDepth)};             // st_q_deallocating
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned ldQDepth = archConfig.getLdQDepth();
      unsigned stQDepth = archConfig.getStQDepth();
      return {t.Array(ldQDepth, stQDepth)};  // store_is_older
    }
  }];
}

#endif // BANBA_ORDER_MATRIX_OPS_TD
