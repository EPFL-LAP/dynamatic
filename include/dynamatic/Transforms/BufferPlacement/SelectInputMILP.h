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
/// two data inputs are channels in the CFDFC.
/// We try to adapt the method described in the FPGA20 paper:
///    "(1) we include into the throughput constraints each Select input channel
///         that is on a noncyclic path, as this latency will never compromise
///         throughput;
///     (2) if the Select has a single input on a cyclic path, we exclude the
///         corresponding input channel from the throughput constraints; and
///     (3) if the Select has both inputs on cyclic paths, we exclude the input
///         channel on the cycle with more sequential stages.""
///
/// For any given CFDFC:
///    - We split the CFDFC in SCCs.
///    - For each SCC, we group the select units by condition (to ensure that
///    two
///      select units with the same condition will not get different inputs
///      excluded, which would be nonsensical)
///    - For each SCC, we collect all select units' inputs iff both inputs of
///      the unit are contained in the SCC (we will call these "free inputs").
///      This covers point (1) from above since an input not being in any SCC
///      means it is not on a cyclic path, and those will not be considered for
///      exclusion. It covers point (2) too, as select units that have only one
///      input in the SCC (i.e., only one input on a cyclci path) will also not
///      be considered.
///    - We then build an MILP for the free inputs:
///      - Each channel (excpet backedges) gets a constraint
///          start[consumer] ≥ start[producer] + latency[producer]
///      - Each backedge gets a constraint
///          tart[consumer] ≥ start[producer] + latency[producer] − II
///      - Each True/False input of  aselect gets a constraint (bigM is a "large
///        enough" number, see implementation)
///          [True]   start[select] ≥ start[producer] + latency[producer] −
///                     bigM · (1 − keepTrue)
///          [False]  start[select] ≥ start[producer] + latency[producer] −
///                     bigM · keepTrue
///      - We then set the objective (to be minimized) to (smallM is a "small
///        enough" number, see implementation):
///          II  +  smallM · (number of groups that ignore their true input)
///
///      This will effectively minimize II, excluding all those inputs that lie
///      on a cycle with a higher II (corresponding to "the cycle with more
///      sequential stages").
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
