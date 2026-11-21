//===- HandshakeSetBanbaArch.cpp --------------------------------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "dynamatic/Analysis/NameAnalysis.h"
#include "dynamatic/Dialect/Handshake/HandshakeOps.h"
#include "mlir/AsmParser/AsmParser.h"

// [START Boilerplate code for the MLIR pass]
#include "dynamatic/Transforms/Passes.h" // IWYU pragma: keep
namespace dynamatic {
// include tblgen base class definition
#define GEN_PASS_DEF_HANDSHAKESETBANBAARCH
#include "dynamatic/Transforms/Passes.h.inc"
} // namespace dynamatic
// [END Boilerplate code for the MLIR pass]

using namespace mlir;
using namespace dynamatic;
using namespace dynamatic::handshake;

namespace {

struct HandshakeSetBanbaArchPass
    : public dynamatic::impl::HandshakeSetBanbaArchBase<
          HandshakeSetBanbaArchPass> {
  using HandshakeSetBanbaArchBase::HandshakeSetBanbaArchBase;

  void runOnOperation() override {
    handshake::FuncOp funcOp = getOperation();

    // Find the LSQ to configure,
    // by comparing the name of each LSQ's array with the `array` option
    std::optional<LSQOp> arrayLsqOp;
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
        arrayLsqOp = lsqOp;
    }
    if (!arrayLsqOp) {
      llvm::errs() << "No LSQ serves an array named '" << array << "'\n";
      return signalPassFailure();
    }
    LSQOp lsqOp = *arrayLsqOp;

    // Build the full attribute syntax from the pass input
    // so it can be parsed
    std::string serialized = "#banba_config.arch<" + arch + ">";

    // Parse as arch attribute
    auto banbaArchConfig = dyn_cast_if_present<banba_config::ArchConfigAttr>(
        mlir::parseAttribute(serialized, &getContext()));
    if (!banbaArchConfig) {
      llvm::errs() << "Cannot parse '" << arch << "' as a Banba arch\n";
      return signalPassFailure();
    }

    // Update intrinsics to new depth
    lsqOp.setLoadQueueDepth(banbaArchConfig.getLdQDepth());
    lsqOp.setStoreQueueDepth(banbaArchConfig.getStQDepth());

    // Set as LSQ op attribute
    lsqOp.setBanbaArchConfigAttr(banbaArchConfig);
  }
};

} // namespace
