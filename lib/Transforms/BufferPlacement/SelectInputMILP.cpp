//===- SelectInputMILP.cpp - Choose ignored select inputs -------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the MILP that chooses which data input of each select of a CFDFC
// the buffer placement MILP ignores. We try to adapt the method described in
// the FPGA20 paper:
//    "(1) we include into the throughput constraints each Select input channel
//         that is on a noncyclic path, as this latency will never compromise
//         throughput;
//     (2) if the Select has a single input on a cyclic path, we exclude the
//         corresponding input channel from the throughput constraints; and
//     (3) if the Select has both inputs on cyclic paths, we exclude the input
//         channel on the cycle with more sequential stages.""
//
// For any given CFDFC:
//    - We split the CFDFC in SCCs.
//    - For each SCC, we group the select units by condition (to ensure that two
//      select units with the same condition will not get different inputs
//      excluded, which would be nonsensical)
//    - For each SCC, we collect all select units' inputs iff both inputs of
//      the unit are contained in the SCC (we will call these "free inputs").
//      This covers point (1) from above since an input not being in any SCC
//      means it is not on a cyclic path, and those will not be considered for
//      exclusion. It covers point (2) too, as select units that have only one
//      input in the SCC (i.e., only one input on a cyclci path) will also not
//      be considered.
//    - We then build an MILP for the free inputs:
//      - Each channel (excpet backedges) gets a constraint
//          start[consumer] ≥ start[producer] + latency[producer]
//      - Each backedge gets a constraint
//          tart[consumer] ≥ start[producer] + latency[producer] − II
//      - Each True/False input of  aselect gets a constraint (bigM is a "large
//        enough" number, see implementation)
//          [True]   start[select] ≥ start[producer] + latency[producer] −
//                     bigM · (1 − keepTrue)
//          [False]  start[select] ≥ start[producer] + latency[producer] −
//                     bigM · keepTrue
//      - We then set the objective (to be minimized) to (smallM is a "small
//        enough" number, see implementation)
//          II  +  smallM · (number of groups that ignore their true input)
//
//      This will effectively minimize II, excluding all those inputs that lie
//      on a cycle with a higher II (corresponding to "the cycle with more
//      sequential stages").
//
//===----------------------------------------------------------------------===//

#include "dynamatic/Transforms/BufferPlacement/SelectInputMILP.h"
#include "dynamatic/Dialect/Handshake/HandshakeOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include <string>

using namespace dynamatic;
using namespace dynamatic::buffer;

/// Weight of the tie-break that prefers ignoring false inputs. Cycles usually
/// carry a single token, so IIs are whole numbers and differ by at least 1; the
/// tie-break never outweighs that as long as there are fewer than 1_000_000
/// groups.
static constexpr double TIE_BREAK_WEIGHT = 1e-6;

/// Follows a value up through forks, so that copies of the same value share
/// the same root.
static Value getForkRoot(Value value) {
  while (Operation *defOp = value.getDefiningOp()) {
    if (!isa<handshake::ForkOp, handshake::LazyForkOp>(defOp))
      break;
    value = defOp->getOperand(0);
  }
  return value;
}

SelectInputMILP::SelectInputMILP(CPSolver::SolverKind solverKind, int timeout,
                                 const CFDFC &cf,
                                 const TimingDatabase &timingDB,
                                 double targetPeriod,
                                 const llvm::Twine &writeTo)
    : MILP<SmallVector<Value>>(solverKind, timeout, writeTo) {
  // Group the selects with both data inputs in the CFDFC by the their condition
  // (the "root" of it, to be precise)
  llvm::DenseMap<Value, unsigned> groupOfRoot;
  for (Operation *op : cf.getUnits()) {
    auto selOp = dyn_cast<handshake::SelectOp>(op);
    if (!selOp || !cf.contains(selOp.getTrueValue()) ||
        !cf.contains(selOp.getFalseValue()))
      continue;
    auto [it, inserted] = groupOfRoot.try_emplace(
        getForkRoot(selOp.getCondition()), keepTrueVars.size());
    if (inserted) {
      keepTrueVars.push_back(model->addVar(
          "keepTrue_" + std::to_string(it->second), BOOLEAN, 0, 1));
    }
    freeInputs[selOp.getTrueValue()] = {it->second, /*isTrueInput=*/true};
    freeInputs[selOp.getFalseValue()] = {it->second, /*isTrueInput=*/false};
  }

  // Map each unit to its SCC. The ghost entry unit gets an SCC of its own
  // (which never contains a channel).
  llvm::DenseMap<const CFUnit *, unsigned> sccOf;
  unsigned numSCCs = 0;
  for (auto it = llvm::scc_begin(&cf); !it.isAtEnd(); ++it, ++numSCCs) {
    for (const CFUnit *unit : *it)
      sccOf[unit] = numSCCs;
  }
  auto isInsideSCC = [&](const CFChannel *channel) {
    return sccOf[channel->getSrc()] == sccOf[channel->getDst()];
  };

  // We onyl consider SCCs that contain a free select input.
  // Remember that if a channel is in an SCC, then so are its source and
  // destination.
  llvm::SetVector<unsigned> relevantSCCs;
  for (const CFChannel *channel : cf.getCFChannels()) {
    if (relevantSCCs.contains(sccOf[channel->getSrc()]))
      continue;
    if (freeInputs.contains(channel->getValue()) && isInsideSCC(channel))
      relevantSCCs.insert(sccOf[channel->getSrc()]);
  }
  if (relevantSCCs.empty())
    return;

  llvm::MapVector<unsigned, CPVar> iiVars;
  for (unsigned scc : relevantSCCs) {
    iiVars.try_emplace(
        scc, model->addVar("II_" + std::to_string(scc), REAL, 0, std::nullopt));
  }

  // Start times of the units of relevant SCCs. They need no upper bound: start
  // times that satisfy all constraints and stay below the total latency
  // always exist, which BIG_M covers.
  llvm::DenseMap<const CFUnit *, CPVar> startVars;
  llvm::DenseMap<const CFUnit *, double> latency;
  double totalLatency = 0.0;
  for (auto [idx, unit] : llvm::enumerate(cf.getCFUnits())) {
    if (!relevantSCCs.contains(sccOf[unit]))
      continue;
    FailureOr<double> lat =
        timingDB.getLatency(unit->getOp(), SignalType::DATA, targetPeriod);
    double unitLatency = succeeded(lat) && *lat > 0.0 ? *lat : 0.0;
    latency[unit] = unitLatency;
    totalLatency += unitLatency;
    startVars[unit] =
        model->addVar("start_" + std::to_string(idx), REAL, 0, std::nullopt);
  }
  // We need bigM to be large enough such that it can "turn off" the constraint
  // of an ignored select input, as long as the total latency of the CFDFC stays
  // below half of it.
  double bigM = totalLatency * 2 - 1;

  for (auto [idx, channel] : llvm::enumerate(cf.getCFChannels())) {
    const CFUnit *src = channel->getSrc();
    unsigned scc = sccOf[src];

    if (!isInsideSCC(channel) || !relevantSCCs.contains(scc))
      continue;

    LinExpr earliestStart = startVars[src] + latency[src];
    if (channel->isBackedge())
      earliestStart -= iiVars[scc];
    if (auto it = freeInputs.find(channel->getValue());
        it != freeInputs.end()) {
      CPVar &keepTrue = keepTrueVars[it->second.group];
      LinExpr ignored =
          it->second.isTrueInput ? 1 - keepTrue : LinExpr(keepTrue);
      earliestStart -= bigM * ignored;
    }
    model->addConstr(startVars[channel->getDst()] >= earliestStart,
                     "channel_" + std::to_string(idx));
  }

  LinExpr cost = 0;
  for (auto &[scc, ii] : iiVars)
    cost += ii;
  for (CPVar &keepTrue : keepTrueVars)
    cost += TIE_BREAK_WEIGHT * (1 - keepTrue);
  model->setMaximizeObjective(-cost);
  markReadyToOptimize();
}

void SelectInputMILP::extractResult(SmallVector<Value> &ignored) {
  for (auto &[channel, input] : freeInputs) {
    bool keepTrue = model->getValue(keepTrueVars[input.group]) > 0.5;
    if (keepTrue != input.isTrueInput)
      ignored.push_back(channel);
  }
}
