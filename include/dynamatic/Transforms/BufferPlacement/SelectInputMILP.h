//===- SelectInputMILP.h - Choose ignored select inputs ---------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares an MILP that chooses, for each select of a CFDFC, which data input
// the buffer placement MILP should ignore.
//
//===----------------------------------------------------------------------===//

#ifndef DYNAMATIC_TRANSFORMS_BUFFERPLACEMENT_SELECTINPUTMILP_H
#define DYNAMATIC_TRANSFORMS_BUFFERPLACEMENT_SELECTINPUTMILP_H

#include "dynamatic/Support/MILP.h"
#include "dynamatic/Support/TimingModels.h"
#include "dynamatic/Transforms/BufferPlacement/Utils/CFDFC.h"
#include "llvm/ADT/MapVector.h"

namespace dynamatic {
namespace buffer {

/// Chooses which data input to ignore for every select unit of a CFDFC whose
/// two data inputs are channels in the CFDFC. This generalizes the rule of
/// excluding the select input on the cycle with the most sequential stages:
/// for a single select, that remains true, and when selects interact,
/// the MILP chooses to keep the combination of inputs whose slowest cycles are
/// fastest. Select units that share a condition will keep the same (True/False)
/// input.
///
/// Every unit gets a start time, and every channel requires its consumer to
/// start after its producer's latency. Backedges carry one token, which lets
/// their consumer start II earlier.
///
/// Cycles never leave their strongly connected component (SCC), so only
/// channels inside an SCC are modeled, and only SCCs containing a select input
/// that can be ignored, since the II of the others does not depend on the
/// choice. Each such SCC gets its own II, so that a slower cycle does not hide
/// the choices in a faster one. The objective minimizes the sum of these IIs
/// and, with a much smaller weight, the number of groups that ignore their
/// true inputs (the legacy implementation ignored false inputs by default, in
/// case of a "tie" we preserve this behavior).
///
/// The result is the list of channels to remove from the (original) CFDFC.
class SelectInputMILP : public MILP<SmallVector<Value>> {
public:
  SelectInputMILP(CPSolver::SolverKind solverKind, int timeout, const CFDFC &cf,
                  const TimingDatabase &timingDB, double targetPeriod,
                  const llvm::Twine &writeTo = "");

  /// Returns whether the choice of at least one select input can change the
  /// II of the CFDFC.
  bool hasChoice() { return isReadyForOptimization(); }

protected:
  void extractResult(SmallVector<Value> &ignored) override;

private:
  /// A data input of a select whose two data inputs are in the CFDFC.
  struct FreeInput {
    unsigned group;
    bool isTrueInput;
  };

  /// One variable per group of selects; 1 means "keep the true inputs".
  SmallVector<CPVar> keepTrueVars;
  /// The free inputs, keyed by their channel.
  llvm::MapVector<Value, FreeInput> freeInputs;
};

} // namespace buffer
} // namespace dynamatic

#endif // DYNAMATIC_TRANSFORMS_BUFFERPLACEMENT_SELECTINPUTMILP_H
