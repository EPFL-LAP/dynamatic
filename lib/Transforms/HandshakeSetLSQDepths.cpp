//===- HandshakeSetLSQDepths.cpp --------------------------------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "dynamatic/Analysis/NameAnalysis.h"
#include "dynamatic/Dialect/Handshake/HandshakeOps.h"

// [START Boilerplate code for the MLIR pass]
#include "dynamatic/Transforms/Passes.h" // IWYU pragma: keep
namespace dynamatic {
// include tblgen base class definition
#define GEN_PASS_DEF_HANDSHAKESETLSQDEPTHS
#include "dynamatic/Transforms/Passes.h.inc"
} // namespace dynamatic
// [END Boilerplate code for the MLIR pass]

using namespace mlir;
using namespace dynamatic;
using namespace dynamatic::handshake;

namespace {

struct HandshakeSetLSQDepthsPass
    : public dynamatic::impl::HandshakeSetLSQDepthsBase<
          HandshakeSetLSQDepthsPass> {
  using HandshakeSetLSQDepthsBase::HandshakeSetLSQDepthsBase;

  void runOnOperation() override {
    handshake::FuncOp funcOp = getOperation();

    // 'findArrayLsqOp' returns the LSQ which is connected to the specified
    // array, by comparing the name of each LSQ's array with the `array` option.
    // When no LSQ is connected to the specified array,
    // 'findArrayLsqOp' returns std::nullopt.
    auto findArrayLsqOp = [&]() -> std::optional<LSQOp> {
      for (LSQOp lsqOp : funcOp.getOps<LSQOp>()) {
        Value lsqArray = lsqOp.getMemRef();

        StringRef arrayName;
        if (auto arg = dyn_cast<BlockArgument>(lsqArray)) {
          // When an LSQ serves a function argument array,
          // the array name is saved as the arg name of the block arg
          arrayName = funcOp.getArgName(arg.getArgNumber()).getValue();
        } else {
          // The name of an internal array is not present in the IR:
          // the `array` pass option must equal the name of the RAM operation
          // that provides the LSQ's memref (this is not ideal)
          arrayName = getUniqueName(lsqArray.getDefiningOp());
        }

        // If the names match, this is the LSQ we are looking for
        if (arrayName == array)
          return lsqOp;
      }

      return std::nullopt;
    };

    std::optional<LSQOp> arrayLsqOp = findArrayLsqOp();

    if (arrayLsqOp) {
      arrayLsqOp->setLoadQueueDepth(loadQueueDepth);
      arrayLsqOp->setStoreQueueDepth(storeQueueDepth);
    } else {
      llvm::errs() << "No LSQ serves an array named '" << array << "'\n";
      signalPassFailure();
    }
  }
};

} // namespace
