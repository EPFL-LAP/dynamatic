//===- MemDepAnalysis.cpp ---------------------------------------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// Usage 1: Legacy Dynamatic's memory analysis based on Polly
///
/// ```
/// opt input.ll \
///   -load-pass-plugin "$DYNAMATIC_DIR/build/lib/MemDepAnalysis.so"
///   -passes="mem-dep-analysis" \
///   -polly-process-unprofitable \
///   > output.ll
/// ```
///
/// Usage 2: A implementation based on "llvm/Analysis/DependenceAnalysis.h". We
/// use this to supply constraints to SDC-based static scheduling. This option
/// is enabled by using the flag `-use-dependence-analysis`
///
/// ```
/// opt input.ll \
///   -load-pass-plugin "$DYNAMATIC_DIR/build/lib/MemDepAnalysis.so"
///   -passes="mem-dep-analysis" \
///   -use-dependence-analysis \
///   > output.ll
/// ```
///
///
//===----------------------------------------------------------------------===//
#include "polly/ScopDetection.h"
#include "polly/ScopInfo.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/RegionInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include <deque>
#include <stdlib.h>
#include <utility>

#include "llvm/Analysis/ValueTracking.h"

#include "dynamatic/Analysis/NameAnalysis.h"
#include "dynamatic/Support/MemoryDependency.h"
#include "llvm/Analysis/ValueTracking.h"

#include "llvm/Analysis/DependenceAnalysis.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "mem-dep-analysis"

using namespace llvm;
using namespace polly;

static cl::opt<bool> useDependenceAnalysis(
    "use-dependence-analysis", cl::init(false),
    cl::desc("Use the memory dependency analysis based on "
             "llvm/Analysis/DependenceAnalysis.h instead of the one based on "
             "polly"));

namespace {

class InstructionDependenceInfo {
public:
  InstructionDependenceInfo(const LoopInfo &li) : loopInfo(li) {}

  /// \brief: Query whether dstInst is has a global in-order instruction
  /// dependence (GIDD) on srcInst, that is, srcInst --GID--> dstInst.
  ///
  /// Reference:
  /// https://ieeexplore.ieee.org/document/8977873
  ///
  /// Returns true if every token coming to dstInst has passed through srcInst
  /// without traversing any BB-edge that would increment common induction
  /// variables
  ///
  /// NOTE: here our goal is to prove the existence of such a dependency (which
  /// can help us eliminating WAR dependency).
  bool hasTokenDependence(Instruction *dstInst, Instruction *srcInst);

  bool hasRevTokenDependence(Instruction *srcInst, Instruction *dstInst);

private:
  const LoopInfo &loopInfo;
};

struct CFGPath {
  std::vector<BasicBlock *> blocks;
  std::map<BasicBlock *, std::set<llvm::Value *>> vals;
};

bool inLoopLatches(const BasicBlock *bb, const std::set<Loop *> &loopSet) {

  return std::any_of(loopSet.begin(), loopSet.end(),
                     [&bb](Loop *loop) { return loop->getLoopLatch() == bb; });
}

/// \brief: Recursive routine that checks if there is always a path from
/// starting from srcInst.
bool instructionAlwaysDepends(const CFGPath &currentPath, Instruction *srcInst,
                              const std::set<Loop *> &loopSet) {
  BasicBlock *curBB = currentPath.blocks.back();
  std::set<llvm::Value *> activeVals = currentPath.vals.at(curBB);
  std::map<BasicBlock *, std::set<llvm::Value *>> phiDepends;

  /// Determine active values of the current basic block
  /// For each instruction in the current basic block, determine whether it
  /// has been marked as an active dependence in a previous call to
  /// tokenDepends (or if path P was initialized with an active dependence).
  /// when an active dependence is found, add all of its own arguments are
  /// themselves added as active dependences.
  for (auto rit = curBB->rbegin(); rit != curBB->rend(); ++rit) {
    auto *inst = &*rit;
    if (isa<UncondBrInst, CondBrInst>(inst) || isa<DbgInfoIntrinsic>(inst))
      continue;

    // If this instruction is an not active dependence, ignore it
    if (activeVals.find(inst) == activeVals.end())
      continue;
    // Else, its operands are active dependences too
    if (auto *phiNode = dyn_cast<PHINode>(inst)) {
      // For Phi nodes, the active dependent values may be different in the
      // different predecessors BB, so we store them in this map for now. We
      // add it to the Path.Val set before recursive calls
      for (auto &predBB : phiNode->blocks()) {
        auto *value = phiNode->getIncomingValueForBlock(predBB);
        if (!(isa<Argument>(value) || isa<Constant>(value)))
          phiDepends[predBB].insert(value);
      }
    } else {
      for (auto *op : inst->operand_values())
        if (!(isa<Argument>(op) || isa<Constant>(op)))
          activeVals.emplace(op);
    }
  }

  bool depends = true;
  if (srcInst->getParent() == curBB) {
    // If through successive tokenDepends calls we have reached the basic
    // block containing I_A, check whether I_A has been added to the list of
    // active dependences. If so, dependency is met.
    depends = activeVals.find(srcInst) != activeVals.end();
  } else {
    SmallVector<BasicBlock *, 2> validPredBBs;
    for (auto *predBB : predecessors(curBB)) {
      // This depends on having a canonical loop structure. Loops will have a
      // single latch with a single successor: the loop header.  Continuing
      // across an edge from a latch to header for any loop in LS is not
      // allowed.
      if (!(inLoopLatches(predBB, loopSet) ||
            (currentPath.vals.count(predBB) &&
             currentPath.vals.at(predBB) == activeVals))) {
        validPredBBs.push_back(predBB);
      }
    }

    // If we have reached a point where active values has been determined,
    // but there are no valid predecessors to produce these values, then
    // dependency is not met.
    depends = !validPredBBs.empty();

    // Else, for each predecessor block, propagate the active values from
    // this basic block (plus any potential active values from phi-nodes
    // with incoming values for the given predecessor block) into a
    // successive call to tokenDepends.
    for (auto *predBB : validPredBBs) {
      if (!depends)
        break;

      CFGPath predBBPath = currentPath;
      predBBPath.blocks.emplace_back(predBB);
      predBBPath.vals[predBB] = activeVals;
      auto it = phiDepends.find(predBB);
      if (it != phiDepends.end())
        for (const auto &val : it->second)
          predBBPath.vals[predBB].insert(val);

      // NOTE: we use "&" because our aim is that the dependency is always
      // there, regardless of the control flow.
      depends &= instructionAlwaysDepends(predBBPath, srcInst, loopSet);
    }
  }

  return depends;
}

static bool instructionAlwaysRevDepends(CFGPath path, Instruction *dstInst,
                                        std::set<Loop *> &ls) {
  int len = path.blocks.size();
  BasicBlock *curBb = path.blocks.back();
  BasicBlock *predBb = (len > 1) ? path.blocks[len - 2] : nullptr;
  auto activeVals = path.vals[curBb];

  /// Determine active values of the current basic block
  /// For each instruction in the current basic block, its operands are
  /// checked to see whether they are present in the current set of active
  /// dependences.
  /// If so, the instruction which has the operand is itself reverse
  /// dependent.
  for (auto &inst : *curBb) {
    if (isa<UncondBrInst, CondBrInst>(&inst) || isa<DbgInfoIntrinsic>(&inst))
      continue;

    std::vector<Value *> operands;
    if (const auto *pi = dyn_cast<PHINode>(&inst)) {
      /* For a PHI node, the only relevant operand is decided by the
       * prev BB */
      if (predBb != nullptr)
        operands.push_back(pi->getIncomingValueForBlock(predBb));
    } else {
      for (auto *op : inst.operand_values())
        operands.push_back(op);
    }
    /* If any of the operands has revdep on LI, this value does too */
    for (auto *op : operands)
      if (activeVals.find(op) != activeVals.end())
        activeVals.insert(&inst);
  }

  bool depends = true;
  if (dstInst->getParent() == curBb) {
    depends = activeVals.find(dstInst) != activeVals.end();
  } else if (inLoopLatches(curBb, ls)) {
    /* This depends on having a canonical loop structure. Loops will
     * have a single latch with a single successor: the loop header.
     * Continuing across an edge from a latch to header for any loop in
     * LS is not allowed. */
  } else {
    const unsigned numSucc = curBb->getTerminator()->getNumSuccessors();
    depends = (numSucc > 0);

    for (auto *succBB : successors(curBb)) {
      if (!depends)
        break;

      /* Skip successor BB if no active values have been added in this
       * call to TokenRevDepends */
      if (std::find(path.blocks.begin(), path.blocks.end(), succBB) !=
          path.blocks.end()) {
        if (path.vals[succBB] == activeVals)
          continue;
      }

      /* If next BB has not been sufficiently explored, explore again */
      CFGPath succBBPath = path;
      succBBPath.blocks.push_back(succBB);
      succBBPath.vals[succBB] = activeVals;

      depends &= instructionAlwaysRevDepends(succBBPath, dstInst, ls);
    }
  }
  return depends;
}

bool InstructionDependenceInfo::hasTokenDependence(Instruction *dstInst,
                                                   Instruction *srcInst) {
  CFGPath cfgPath;
  auto *bb = dstInst->getParent();
  cfgPath.blocks.push_back(bb);
  cfgPath.vals[bb] = {dstInst};
  auto loopSet = std::set<Loop *>();
  for (Loop *loop = loopInfo.getLoopFor(dstInst->getParent()); loop != nullptr;
       loop = loop->getParentLoop())
    loopSet.insert(loop);
  return instructionAlwaysDepends(cfgPath, srcInst, loopSet);
}

bool InstructionDependenceInfo::hasRevTokenDependence(Instruction *srcInst,
                                                      Instruction *dstInst) {
  CFGPath p;
  auto *bb = srcInst->getParent();
  p.blocks.push_back(bb);
  p.vals[bb] = {srcInst};

  auto loopSet = std::set<Loop *>();
  for (Loop *loop = loopInfo.getLoopFor(dstInst->getParent()); loop != nullptr;
       loop = loop->getParentLoop())
    loopSet.insert(loop);

  return instructionAlwaysRevDepends(p, dstInst, loopSet);
}

std::optional<int64_t> getDistance(Dependence *d) {
  unsigned innerMostLoopLevel = d->getLevels();

  if (innerMostLoopLevel == 0) {
    LLVM_DEBUG({
      llvm::errs() << "The two memory accesses are not surrounded by any "
                      "common loops, returning a null distance.\n";
    });
    return std::nullopt;
  }

  const auto *dist = d->getDistance(innerMostLoopLevel);

  LLVM_DEBUG(llvm::errs() << "Distance cannot be calculated at all!");
  if (!dist)
    return std::nullopt;

  if (const auto *distScev = dyn_cast<SCEVConstant>(dist)) {
    auto apInt = distScev->getAPInt();
    // llvm::errs() << "Dist (const): " << apInt.getSExtValue() << "\n";
    return apInt.getSExtValue();
  }

  LLVM_DEBUG(
      llvm::errs() << "Conservatively choose a value based on BB ordering!";);
  LLVM_DEBUG(d->dump(llvm::errs()););
  return std::nullopt;
}

} // namespace

using InstPairType = std::pair<Instruction *, Instruction *>;

// Terminology: a memory dependence srcAccess -> dstAccess means that srcAccess
// has to access the memory before dstAccess does. It exists if all of the
// following hold for some execution of srcAccess and some execution of
// dstAccess:
// 1. at least one of the two is a write,
// 2. both access the same address,
// 3. srcAccess comes before dstAccess in program order, and
// 4. nothing else (e.g., the dataflow) already enforces that order at runtime.
//
// A dependence is directed: dstAccess -> srcAccess is a separate dependence.

namespace {

/// \brief: Which of the three things an analysis can have established about
/// one ordered pair of memory accesses.
enum class DependenceKind {
  /// No analysis has been able to say anything about this pair yet.
  Unknown = 0,
  /// The dependence definitely exists: the two accesses may touch the same
  /// address, and their relative order has to be enforced at runtime.
  ProvenTrue,
  /// The dependence definitely does not exist: either the accesses can never
  /// touch the same address, or their order is already enforced by something
  /// else (e.g., by the dataflow itself).
  ProvenFalse,
};

/// \brief: What a memory analysis has established about one ordered pair of
/// memory accesses.
struct DependenceState {
  DependenceKind kind = DependenceKind::Unknown;
  /// The nesting level of the loop carrying the dependence. Only meaningful for
  /// `ProvenTrue`, and 0 otherwise.
  unsigned loopDepth = 0;
  /// The iteration distance: srcAccess in iteration i has to go before
  /// dstAccess in iteration i + `distance`. Only meaningful for `ProvenTrue`,
  /// and 0 otherwise.
  unsigned distance = 0;

  static DependenceState unknown() { return {}; }
  static DependenceState provenFalse() {
    return {DependenceKind::ProvenFalse, 0, 0};
  }
  static DependenceState provenTrue(unsigned loopDepth, unsigned distance) {
    return {DependenceKind::ProvenTrue, loopDepth, distance};
  }
};

/// \brief: A short, human-readable spelling of a dependence state, for
/// analyses that want to log individual decisions.
[[maybe_unused]] llvm::StringRef toString(DependenceState state) {
  switch (state.kind) {
  case DependenceKind::Unknown:
    return "unknown";
  case DependenceKind::ProvenTrue:
    return "proven-true";
  case DependenceKind::ProvenFalse:
    return "proven-false";
  }
  llvm_unreachable("unhandled DependenceKind");
}

/// \brief: A single character standing for a dependence state, used when
/// printing the matrix as a grid.
char toChar(DependenceState state) {
  switch (state.kind) {
  case DependenceKind::Unknown:
    return '?';
  case DependenceKind::ProvenTrue:
    return 'T';
  case DependenceKind::ProvenFalse:
    return 'F';
  }
  llvm_unreachable("unhandled DependenceKind");
}

/// \brief: Collects every load and store of a function, in program order.
std::vector<Instruction *> collectMemoryAccesses(Function &llvmFunction) {
  std::vector<Instruction *> accesses;
  for (BasicBlock &bb : llvmFunction)
    for (Instruction &inst : bb)
      if (isa<LoadInst, StoreInst>(inst))
        accesses.push_back(&inst);
  return accesses;
}

/// \brief: The state of every ordered pair of memory accesses in a function.
///
/// The matrix maps each (source, destination) pair to its state, where the
/// source is the *predecessor* of the dependence and the destination its
/// *successor*: the entry of `(src, dst)` answers "must `src` be ordered before
/// `dst`?". It is therefore asymmetric, and `(src, dst)` and `(dst, src)` are
/// two independent entries; the diagonal is present but meaningless, since an
/// access is never a dependence of itself.
///
/// This is meant to be the shared substrate for the various analyses in this
/// pass: each analysis refines the entries it can prove, and the final set of
/// dependence edges is read off the matrix once they have all run.
class DependenceMatrix {
public:
  /// Builds a matrix covering `accesses`, with every entry set to `Unknown`.
  explicit DependenceMatrix(llvm::ArrayRef<Instruction *> accesses)
      : accesses(accesses.begin(), accesses.end()) {
    for (Instruction *srcAccess : accesses)
      for (Instruction *dstAccess : accesses)
        states.insert({{srcAccess, dstAccess}, DependenceState::unknown()});
  }

  /// The memory accesses covered, in the order in which they were given.
  llvm::ArrayRef<Instruction *> getAccesses() const { return accesses; }

  /// \brief: What is currently known about the dependence srcAccess ->
  /// dstAccess. Both must be accesses the matrix covers.
  DependenceState getState(Instruction *srcAccess,
                           Instruction *dstAccess) const {
    const auto *it = states.find({srcAccess, dstAccess});
    assert(it != states.end() &&
           "memory access is not covered by this dependence matrix");
    return it->second;
  }

  /// \brief: Records what an analysis has established about the dependence
  /// srcAccess -> dstAccess. Both must be accesses the matrix covers.
  void setState(Instruction *srcAccess, Instruction *dstAccess,
                DependenceState state) {
    auto *it = states.find({srcAccess, dstAccess});
    assert(it != states.end() &&
           "memory access is not covered by this dependence matrix");
    it->second = state;
  }

  /// \brief: The dependences that are still `Unknown`, as (source,
  /// destination) access pairs. This is what a refinement pass should loop
  /// over: the entries an earlier pass has settled are skipped.
  std::vector<InstPairType> getUnknownDependences() const {
    std::vector<InstPairType> unknownPairs;
    for (const auto &[accessPair, state] : states)
      if (state.kind == DependenceKind::Unknown)
        unknownPairs.push_back(accessPair);
    return unknownPairs;
  }

  /// \brief: The dependence edges the matrix currently describes.
  ///
  /// An edge is produced for every ordered pair that could be a dependence and
  /// has not been proven not to be one, so a pair that is still `Unknown`
  /// conservatively becomes an edge.
  ///
  /// This reads nothing but the matrix: every reason to drop a pair has to
  /// have been written into it as `ProvenFalse` by one of the refinement
  /// passes beforehand (see removeEqual, removeRAR, removeUnequalBase).
  std::vector<InstPairType> getDependencePairs() const {
    std::vector<InstPairType> depPairList;

    for (const auto &[accessPair, state] : states)
      if (state.kind != DependenceKind::ProvenFalse)
        depPairList.push_back(accessPair);

    return depPairList;
  }

  /// \brief: The same edges, grouped by source access and keyed the way the
  /// serialization to LLVM metadata expects.
  ///
  /// One memory access can be the source of several dependences. E.g.,
  ///
  ///   store %location, %data; name = "store1"
  ///   %read_data1 = load %location; name = "load1"
  ///   %read_data2 = load %location; name = "load2"
  ///
  /// has two RAW dependences, (store1, load1) and (store1, load2), and both
  /// are annotated on store1 as a single list [dep1, dep2]. Each source
  /// therefore maps to one `LLVMMemDependency` holding all of its
  /// destinations.
  ///
  /// `nameMapping` must name every access the matrix covers, as produced by
  /// `nameAllLoadStores`.
  std::map<Instruction *, LLVMMemDependency> toDependencyMap(
      const std::map<Instruction *, std::string> &nameMapping) const;

  /// \brief: Prints the matrix as a grid of one character per entry ('T' for
  /// proven true, 'F' for proven false, '?' for unknown), rows being sources
  /// and columns destinations, preceded by the legend of access indices.
  void print(llvm::raw_ostream &os) const {
    os << "Dependence matrix over " << accesses.size() << " memory accesses, "
       << getUnknownDependences().size()
       << " entries still unknown (rows: source/predecessor, columns: "
          "destination/successor):\n";
    for (auto [idx, access] : llvm::enumerate(accesses))
      os << "  [" << idx << "]" << *access << "\n";
    for (Instruction *srcAccess : accesses) {
      os << "  ";
      for (Instruction *dstAccess : accesses)
        os << toChar(getState(srcAccess, dstAccess));
      os << "\n";
    }
  }

private:
  /// The accesses covered, in the order in which they were given.
  llvm::SmallVector<Instruction *> accesses;
  /// The state of every (source, destination) pair. A MapVector iterates in
  /// insertion order, so the result does not depend on pointer values.
  llvm::MapVector<InstPairType, DependenceState> states;
};

} // namespace

/// \brief: Is there a dependence srcAccess -> dstAccess within a single
/// iteration of the loops the two accesses share?
///
/// We need this check because neither analysis below answers the question for
/// every pair:
/// - LLVM's DependenceAnalysis does not tell the two directions apart within
///   one iteration: it reports a distance of 0 for both. We also only query it
///   for pairs inside one basic block.
/// - The Polly-based analysis compares the sets of addresses accessed per
///   iteration, which says nothing about the order inside an iteration.
///
/// This needs both of the following to hold for that one iteration:
/// - the two may touch the same address (according to LLVM's alias analysis),
///   and
/// - dstAccess can execute after srcAccess in program order. Otherwise
///   dstAccess is meant to go first, which is the opposite dependence.
///
/// Whether the two can actually be reordered at runtime is not checked here: we
/// conservatively assume that they can.
///
/// Two accesses that share no loop, as in
///
///   A[j] = ...;
///   A[k] = ...;
///
/// have no other iteration to conflict in. The code they share then counts as
/// one single iteration, so for them this answers whether there is a dependence
/// at all (see removeNonAliasing).
bool isDependenceInSameIteration(Instruction *srcAccess, Instruction *dstAccess,
                                 AAManager::Result &aliasAnalysis,
                                 const LoopInfo &loopInfo) {
  // Can they touch the same address at all, for one valuation of the
  // surrounding induction variables?
  if (aliasAnalysis.alias(MemoryLocation::get(srcAccess),
                          MemoryLocation::get(dstAccess)) ==
      AliasResult::NoAlias)
    return false;

  // Inside one basic block, execution order within an iteration is exactly
  // program order.
  if (srcAccess->getParent() == dstAccess->getParent())
    return srcAccess->comesBefore(dstAccess);

  // Across blocks, a path that stays inside one iteration is one that never
  // goes around a back edge of a loop the two accesses share, so blocking
  // those latches turns plain CFG reachability into the same-iteration
  // question. When they share no loop, the latch set is empty and this
  // degenerates to "can dstAccess ever follow srcAccess".
  llvm::SmallPtrSet<BasicBlock *, 4> backEdgeSources;
  for (const Loop *loop = loopInfo.getLoopFor(srcAccess->getParent());
       loop != nullptr; loop = loop->getParentLoop()) {
    if (!loop->contains(dstAccess->getParent()))
      continue;
    llvm::SmallVector<BasicBlock *, 4> latches;
    loop->getLoopLatches(latches);
    backEdgeSources.insert(latches.begin(), latches.end());
  }

  return isPotentiallyReachable(srcAccess, dstAccess, &backEdgeSources);
}

/// \brief: An data container class that represents the analysis data from the
/// Scop.
/// https://www.cs.colostate.edu/~pouchet/software/polyopt/doc/htmltexinfo/Specifics-of-Polyhedral-Programs.html.
class ScopAnalysisInfo {
  LoopInfo *loopInfo;
  InstructionDependenceInfo instrDependenceInfo;

  int scopMinDepth;
  std::vector<Instruction *> memInsts;
  std::map<Instruction *, isl::map> instToCurrentMap;
  std::map<Instruction *, int> instToLoopDepth;
  std::map<Instruction *, llvm::Value *> instToBase;
  /// Each Minimized Scop has a separate context. This ensures that trying to
  /// intersect maps for instructions from separate Scops will raise an error
  isl::ctx ctx;
  // Used by the dependsInternal() function
  std::map<InstPairType, bool> dependsCache;
  std::set<InstPairType> outstandingDependsQueries;

  /// \brief (needs proof-read here): Find the loop depth of the inner most
  /// common loop that contains both instructions.
  int getInnerMostCommonLoopDepth(Instruction *i0, Instruction *i1) {
    const auto *bb0 = i0->getParent();
    const auto *bb1 = i1->getParent();
    int depth0 = loopInfo->getLoopDepth(bb0);
    int depth1 = loopInfo->getLoopDepth(bb1);
    Loop *l0 = loopInfo->getLoopFor(bb0);
    Loop *l1 = loopInfo->getLoopFor(bb1);

    // NOTE: These two while loops attempt to find the common loop (not
    // necessarily the outer-most) that contains both instructions.
    while (depth0 > depth1) {
      l0 = l0->getParentLoop();
      depth0--;
    }
    while (depth1 > depth0) {
      l1 = l1->getParentLoop();
      depth1--;
    }

    // NOTE: Keep reducing loop depths until they match, or we reach outside all
    // loops (i.e., depth0 == 0).
    while (l1 != l0 && depth0-- > 0) {
      l0 = l0->getParentLoop();
      l1 = l1->getParentLoop();
    }

    return depth0;
  }

  /// \brief: Is this access one of the ones this Scop covers?
  bool isCovered(Instruction *inst) const {
    return instToCurrentMap.count(inst) > 0;
  }

  /// \brief: Returns the indices that `inst` accesses, as a map from an
  /// iteration of the surrounding loops to the set of indices accessed.
  ///
  /// - `depthToKeep`: how many loops of the Scop, counted from the outermost
  ///   one, the map distinguishes iterations of. The indices accessed over all
  ///   iterations of the remaining, deeper loops are merged. With 0, the result
  ///   is the set of all indices that `inst` ever accesses in the Scop.
  /// - `getFuture`: if false, an iteration is mapped to the indices accessed in
  ///   that iteration itself. If true, it is mapped to the indices accessed in
  ///   all strictly later iterations of the kept loops (excluding the iteration
  ///   itself). Has no effect if `depthToKeep` is 0.
  isl::map getMap(Instruction *inst, unsigned int depthToKeep, bool getFuture) {

    const auto currentMap = instToCurrentMap[inst];

    auto inDimsToBeChecked = currentMap.dim(isl::dim::in);

    if (inDimsToBeChecked.is_error())
      llvm::report_fatal_error(
          "Fail to extraction the input dim of currentMap!");

    unsigned inDimValue = static_cast<unsigned>(inDimsToBeChecked);

    assert(inDimValue >= depthToKeep);

    isl::map retMap = currentMap.project_out(isl::dim::in, depthToKeep,
                                             inDimValue - depthToKeep);
    if (getFuture && depthToKeep > 0) {
      retMap = makeFutureMap(retMap);
    }
    return removeMapMeta(retMap);
  }

  /// \brief: Functions for modifying isl::map to future forms
  isl::map makeFutureMap(const isl::map &map) {
    isl::map fMap, tmpMap;

    auto nInsToBeChecked = map.dim(isl::dim::in);

    if (nInsToBeChecked.is_error())
      llvm::report_fatal_error("Cannot extract the input dim of map!");

    unsigned nIns = static_cast<unsigned>(nInsToBeChecked);

    /* Add input vars */
    tmpMap = map.add_dims(isl::dim::in, nIns);
    /* Add future constraints on new input variables */
    for (unsigned int i = 1; i <= nIns; i++) {
      isl::map constrMapN = addFutureCondition(tmpMap, i);
      if (i == 1)
        fMap = constrMapN;
      else
        fMap = fMap.unite(constrMapN);
    }
    /* Project out old input vars */
    fMap = fMap.project_out(isl::dim::in, 0, nIns);
    assert(fMap.get() != nullptr);
    return fMap;
  }

  /// \brief: Add constraints on the 'n' most significant dimensions
  isl::map addFutureCondition(const isl::map &map, int n) {

    auto nInsToBeChecked = map.dim(isl::dim::in);

    if (nInsToBeChecked.is_error())
      llvm::report_fatal_error("Cannot extract input dimension of map!");

    int nIns = static_cast<unsigned>(nInsToBeChecked) / 2;
    isl::map constrMap = map;

    isl_local_space *lsp =
        isl_local_space_from_space(map.get_space().release());
    isl::local_space ls = isl::manage(lsp);

    // Add equality constraints on the first 'n - 1' dims, Inequality on the
    // last dim
    for (int i = 0; i < n; i++) {
      isl::constraint c;
      if (i == n - 1) {
        c = isl::constraint::alloc_inequality(ls);
        c = c.set_constant_si(-1);
      } else
        c = isl::constraint::alloc_equality(ls);
      c = c.set_coefficient_si(isl::dim::in, i, 1);
      c = c.set_coefficient_si(isl::dim::in, i + nIns, -1);
      constrMap = constrMap.add_constraint(c);
    }

    return isl::map(constrMap);
  }

  isl::map copyMapMeta(isl::map map, const isl::map &templateMap) {

    isl::id inTupleID = templateMap.get_tuple_id(isl::dim::in);
    isl::id outTupleID = templateMap.get_tuple_id(isl::dim::out);

    map = map.set_tuple_id(isl::dim::in, inTupleID);
    map = map.set_tuple_id(isl::dim::out, outTupleID);

    return map;
  }

  isl::map removeMapMeta(isl::map map) {
    auto emptyID = isl::id::alloc(ctx, "", nullptr);

    map = map.set_tuple_id(isl::dim::in, emptyID);
    map = map.set_tuple_id(isl::dim::out, emptyID);

    return map;
  }

public:
  ScopAnalysisInfo(Scop &scop)
      : instrDependenceInfo(*scop.getLI()), ctx(isl::ctx(isl_ctx_alloc())) {
    loopInfo = scop.getLI();

    // @Jiahui17: Here is my understanding of what the code below is doing, we
    // need a person to proof-read this.
    //
    // clang-format off
    // Calculate scopMinDepth based on first scopStmt.
    // example:
    // for (...) { // <- This is the start of the full loop nest (getRelativeLoopDepth will factor this part out)
    //   if (A[0] > 1) {
    //     // Scop starts from here: notice that, here, by definition, the depth is 1 (hence the assert below)
    //     for (i=0;i<N;++i) { 
    //       tmp_A = A[i][0]; // <- first scop statement (the code below calculates the depth of this??)
    //       for (j=0;j<M;++j) {
    //         tmp_B = B[i][j]; // <- second scop statement
    //         tmp_C = C[i][j]; 
    //         tmp = tmp_A + tmp_B + tmp_C;
    //         D[i][j] = tmp_A;
    //         ...
    //       }
    //     }
    //     // Scop ends at here
    //   }
    // }
    // clang-format on

    auto *bb = scop.begin()->getEntryBlock();
    auto *loop = loopInfo->getLoopFor(bb);
    scopMinDepth = loopInfo->getLoopDepth(bb) - scop.getRelativeLoopDepth(loop);
    assert(scopMinDepth > 0);
  }

  ~ScopAnalysisInfo() = default;

  /// \brief: Use addScopStmt() to add all ScopStmt's in a Scop, then
  /// refineDependences() to write what this Scop proves into the matrix.
  void addScopStmt(ScopStmt &stmt) {
    int depth = loopInfo->getLoopDepth(stmt.getEntryBlock());

    for (auto *inst : stmt.getInstructions())
      // NOTE (@Jiahui17): the call `memcpy` (or any other function that may
      // access the memory more than once) in the main function might be
      // analyzed here and trigger an assertion error. Therefore, CallInst is
      // ignored in our memory dependency analysis
      if (inst->mayReadOrWriteMemory() && !isa<CallInst>(inst)) {
        auto &memoryAccess = stmt.getArrayAccessFor(inst);

        isl::map currentMap = memoryAccess.getLatestAccessRelation();

        isl::map domain = isl::map::from_domain(stmt.getDomain());

        auto outDim = currentMap.dim(isl::dim::out);

        if (outDim.is_error())
          llvm::report_fatal_error("Failed to extract output dimension");

        domain = domain.add_dims(isl::dim::out, static_cast<unsigned>(outDim));

        domain = copyMapMeta(domain, currentMap);

        instToCurrentMap.emplace(inst, currentMap.intersect(domain));

        instToLoopDepth[inst] = depth;
        instToBase[inst] = memoryAccess.getOriginalBaseAddr();
        memInsts.push_back(inst);
      }
  }

  // clang-format off

// \brief: Refines `depMatrix` with the polyhedral information of this Scop.
//
// For each pair of accesses that is still unknown, it intersects the sets of
// addresses the two of them touch. An empty intersection proves they can
// never conflict, so the dependence is `ProvenFalse`. A non-empty one proves
// nothing (the accesses may collide)
//
// Example:
// 1. For ... -> SI -> LI -> ... , SI may affect LI in this and future iterations
//          ↱---------------↵
// intersect store-set with current and future load-set.
//
// 2. For ... -> LI -> SI -> ... , SI may affect LI only in future iterations
//           ↱---------------↵
// intersect store-set with future load-set.
//
// 3. For ... -> SI -> ......     , SI and LI iterations are independent.
//         ↱  -> LI ->     |
//         |---------------↵
// intersect entire store-set with entire load-set.

  // clang-format on
  /// \brief: Does the dataflow already run these two accesses one after the
  /// other, so that the memory system does not have to enforce it?
  ///
  /// This is the GIID property of
  /// https://ieeexplore.ieee.org/document/8977873:
  /// InstructionDependenceInfo proves it by walking the CFG and checking that
  /// every token reaching one of the accesses has passed through the other
  /// without crossing a back edge -- all of dstAccess' inputs come from
  /// srcAccess, or all of srcAccess' outputs reach dstAccess.
  ///
  /// NOTE: these walks report a vacuous true when they stop at an excluded
  /// back edge without reaching their destination, so a "yes" here is weaker
  /// than it looks. It is used only to *permit* the restricted intersection
  /// below, never to disprove a dependence on its own.
  bool isOrderedByDataflow(Instruction *srcAccess, Instruction *dstAccess) {
    return instrDependenceInfo.hasTokenDependence(srcAccess, dstAccess) ||
           instrDependenceInfo.hasRevTokenDependence(srcAccess, dstAccess);
  }

  void refineDependences(DependenceMatrix &depMatrix,
                         AAManager::Result &aliasAnalysis) {
    for (auto [srcAccess, dstAccess] : depMatrix.getUnknownDependences()) {
      // This Scop can only speak about the accesses it covers. Anything else
      // stays unknown, and some other analysis (or the conservative default)
      // has to deal with it.
      if (!isCovered(srcAccess) || !isCovered(dstAccess))
        continue;

      isl::map srcMap, dstMap;

      // We want to rule out srcAccess -> dstAccess when no execution of
      // dstAccess that comes after srcAccess can touch the same address.
      //
      // By default, we compare all the addresses the two ever access. This can
      // keep a dependence that does not exist, e.g., in
      //
      //   for (int i = 0; i < n; i++)
      //     a[i] = a[i] + 5;
      //
      // the store and the load access the same addresses, but no load touches
      // an address that was stored to in an *earlier* iteration, so the RAW
      // dependence can be ruled out.
      //
      // To see this, we compare srcAccess only against the later iterations of
      // dstAccess. Ignoring the current iteration requires that:
      // 1. there is no such dependence within one iteration, and
      // 2. the dataflow already orders the two accesses. Without this, a pair
      //    whose same-iteration order merely happens to be favourable would be
      //    judged on later iterations alone, which is not enough when the Scop
      //    sits inside a loop it does not contain (lu's pivot swap).

      // Default case (at least one of the two requirements does not hold): we
      // conservatively take the sets of ALL indices that srcAccess and
      // dstAccess ever access.
      if (isDependenceInSameIteration(srcAccess, dstAccess, aliasAnalysis,
                                      *loopInfo) ||
          !isOrderedByDataflow(srcAccess, dstAccess)) {
        srcMap = getMap(srcAccess, /*depthToKeep=*/0, /*getFuture=*/false);
        dstMap = getMap(dstAccess, /*depthToKeep=*/0, /*getFuture=*/false);
      } else {
        int commonDepth = getInnerMostCommonLoopDepth(srcAccess, dstAccess);

        // The two share no loop, so there are no other iterations for them
        // to collide in, and alias analysis has just ruled out the only
        // occasion they both execute. NOTE: this leans on the same
        // cross-loop assumption as removeNonAliasing.
        if (commonDepth == 0 && scopMinDepth == 1) {
          depMatrix.setState(srcAccess, dstAccess,
                             DependenceState::provenFalse());
          continue;
        }

        // Only a later iteration of the destination can conflict, so the
        // destination's set is taken over the future iterations only.
        assert(commonDepth - scopMinDepth + 1 >= 0);
        unsigned depthToKeep = commonDepth - scopMinDepth + 1;
        srcMap = getMap(srcAccess, depthToKeep, /*getFuture=*/false);
        dstMap = getMap(dstAccess, depthToKeep, /*getFuture=*/true);
      }

      // Only an answer of "definitely empty" disproves the dependence; an isl
      // error leaves the entry unknown.
      if (srcMap.intersect(dstMap).is_empty().is_true())
        depMatrix.setState(srcAccess, dstAccess,
                           DependenceState::provenFalse());
    }
  }

  std::map<Instruction *, llvm::Value *> &getInstsToBase() {
    return instToBase;
  }

  using iterator = std::vector<Instruction *>::iterator;
  iterator begin() { return memInsts.begin(); }
  iterator end() { return memInsts.end(); }
};

namespace {

void getAllRegions(llvm::Region &region,
                   std::deque<llvm::Region *> &regionQueue) {
  regionQueue.push_back(&region);
  for (const auto &e : region)
    getAllRegions(*e, regionQueue);
}

bool hasMemoryReadOrWrite(ScopStmt &stmt) {
  bool hasRdWr = false;
  for (auto *inst : stmt.getInstructions()) {
    hasRdWr |= inst->mayReadOrWriteMemory();
  }
  return hasRdWr;
}

// Returns the base address produced by the alloca instruction or the global
// constant declaration.
const Value *findBaseInternal(Value *addr) {
  llvm::SmallVector<const llvm::Value *, 2> baseArray;
  getUnderlyingObjects(addr, baseArray);
  if (baseArray.empty()) {
    llvm::report_fatal_error(
        "Cannot determine the base array of the load operation! Aborting...");
  } else if (baseArray.size() > 1) {
    LLVM_DEBUG({
      llvm::errs()
          << "The index value is calculated from multiple base addresses!\n";
      llvm::errs() << "List of addresses:\n";
      for (const auto *addr : baseArray) {
        // Use print() since dump() is unavailable in release builds of LLVM
        addr->print(llvm::errs());
        llvm::errs() << "\n";
      }
    });
    llvm::report_fatal_error(
        "The index value is calculated from multiple distinct base "
        "addresses. This is a currently unsupported IR construction.");
  }
  return baseArray[0];
}

const Value *findBase(Instruction *inst) {
  Value *addr;
  if (auto *loadInst = dyn_cast<LoadInst>(inst)) {
    addr = loadInst->getPointerOperand();
  } else if (auto *storeInst = dyn_cast<StoreInst>(inst)) {
    addr = storeInst->getPointerOperand();
  } else {
    llvm_unreachable("Instruction is not a memory access");
  }

  return findBaseInternal(addr);
}

bool equalBase(Instruction *a, Instruction *b) {
  return findBase(a) == findBase(b);
}

/// \brief: Rules out every pair of an access with itself.
///
/// An access is never a dependence of itself: the diagonal of the matrix is
/// meaningless, and the rest of the pipeline treats a self-edge as a WAW
/// between two executions of one instruction, which the dataflow already
/// orders (see MarkMemoryInterfaces).
void removeEqual(DependenceMatrix &depMatrix) {
  for (Instruction *access : depMatrix.getAccesses())
    depMatrix.setState(access, access, DependenceState::provenFalse());
}

/// \brief: Rules out every read-after-read pair.
///
/// Two loads never conflict, and the rest of the pipeline assumes RAR edges
/// are never recorded.
void removeRAR(DependenceMatrix &depMatrix) {
  for (auto [srcAccess, dstAccess] : depMatrix.getUnknownDependences())
    if (!srcAccess->mayWriteToMemory() && !dstAccess->mayWriteToMemory())
      depMatrix.setState(srcAccess, dstAccess, DependenceState::provenFalse());
}

/// \brief: Rules out every pair of accesses to different base arrays.
///
/// Dynamatic places distinct base arrays in distinct RAMs, so two accesses to
/// different arrays can never conflict. They also end up on different memory
/// interfaces, and an edge across two interfaces would trip the assertions in
/// MemoryInterfaces.
///
/// NOTE: Needs to be ran after removeRAR and removeEqual as
/// equalBase can throw an error for same access and two load queries
void removeUnequalBase(DependenceMatrix &depMatrix) {
  for (auto [srcAccess, dstAccess] : depMatrix.getUnknownDependences())
    if (!equalBase(srcAccess, dstAccess))
      depMatrix.setState(srcAccess, dstAccess, DependenceState::provenFalse());
}

/// \brief: Do the two accesses sit inside at least one common loop?
bool haveCommonLoop(const LoopInfo &loopInfo, Instruction *a, Instruction *b) {
  std::set<const Loop *> loopsOfA;
  for (const Loop *loop = loopInfo.getLoopFor(a->getParent()); loop != nullptr;
       loop = loop->getParentLoop())
    loopsOfA.insert(loop);

  for (const Loop *loop = loopInfo.getLoopFor(b->getParent()); loop != nullptr;
       loop = loop->getParentLoop())
    if (loopsOfA.count(loop) > 0)
      return true;

  return false;
}

/// \brief: Rules out the pairs whose destination can never execute after their
/// source at all.
///
/// Here is an example with a pair of WAW accesses (not in a loop):
///
///   A[j] = ...;
///   A[k] = ...;
///
/// We should only annotate the dependence A[j] -> A[k], but not the other way
/// around, as A[j] never executes after A[k]. For two accesses inside one loop
/// this never fires, because the back edge makes each reachable from the
/// other; there the same rule is applied per iteration, inside
/// isDependenceInSameIteration.
void removeSucceedingPredecessor(DependenceMatrix &depMatrix) {
  for (auto [srcAccess, dstAccess] : depMatrix.getUnknownDependences())
    if (!isPotentiallyReachable(srcAccess, dstAccess))
      depMatrix.setState(srcAccess, dstAccess, DependenceState::provenFalse());
}

/// \brief: Rules out the dependences between accesses that share no loop, and
/// that either never touch the same address or never execute in the order
/// srcAccess, dstAccess.
void removeNonAliasing(DependenceMatrix &depMatrix,
                       AAManager::Result &aliasAnalysis,
                       const LoopInfo &loopInfo) {
  for (auto [srcAccess, dstAccess] : depMatrix.getUnknownDependences()) {
    // Inside a common loop, the two could still conflict across different
    // iterations, which the check below does not look at. Without one, there is
    // no other iteration to consider, so the check below is sufficient.
    if (haveCommonLoop(loopInfo, srcAccess, dstAccess))
      continue;

    if (!isDependenceInSameIteration(srcAccess, dstAccess, aliasAnalysis,
                                     loopInfo))
      depMatrix.setState(srcAccess, dstAccess, DependenceState::provenFalse());
  }
}

std::map<Instruction *, LLVMMemDependency> DependenceMatrix::toDependencyMap(
    const std::map<Instruction *, std::string> &nameMapping) const {
  std::map<Instruction *, LLVMMemDependency> instToDepsMap;

  for (auto &[srcAccess, dstAccess] : getDependencePairs()) {
    assert(nameMapping.count(srcAccess) > 0 && "Unnamed load/store op!");
    assert(nameMapping.count(dstAccess) > 0 && "Unnamed load/store op!");

    // A pair that is still `Unknown` is reported conservatively, with a depth
    // and a distance of 0.
    DependenceState state = getState(srcAccess, dstAccess);

    LLVMMemDependency &deps = instToDepsMap[srcAccess];
    deps.name = nameMapping.at(srcAccess);
    deps.destAndDepthAndDist.emplace_back(nameMapping.at(dstAccess),
                                          state.loopDepth, state.distance);
  }

  return instToDepsMap;
}

/// \brief: an LLVM pass that combines polyhedral and alias analysis to compute
/// a set of dependency edges from the LLVM IR.
struct MemDepAnalysisPass : OptionalPassInfoMixin<MemDepAnalysisPass> {

  // This struct keeps track for every memory instruction:
  // - Is it in any scop (i.e., it is in `instToScopId`)?
  // - Are two instructions in the same scop?
  struct SameScopHelper {
    std::map<Instruction *, int> instToScopId;
    bool sameScop(Instruction *a, Instruction *b) const {
      if (instToScopId.count(a) == 0)
        return false;
      if (instToScopId.count(b) == 0)
        return false;

      return (instToScopId.at(a) == instToScopId.at(b));
    }
  };

  unsigned memCount = 0;

  /// \brief: Applies the polyhedral and dataflow analysis of one Scop to the
  /// dependence matrix, disproving the pairs it can.
  void processScop(Scop &scop, DependenceMatrix &depMatrix,
                   AAManager::Result &aliasAnalysis);

  /// \brief: Loops through the loops in the IR and collect the loads and
  /// stores.
  void processLoop(Loop *l, std::vector<struct LoopMetaData> &loopMetaInfos);

  // Uses "llvm/Analysis/DependenceAnalysis.h"
  void refineWithDependenceAnalysis(Function &llvmFunction,
                                    FunctionAnalysisManager &fam,
                                    DependenceMatrix &depMatrix);

  // Polly-based refinement inherited from the legacy Dynamatic
  void refineWithPollyAnalysis(Function &llvmFunction,
                               FunctionAnalysisManager &fam,
                               DependenceMatrix &depMatrix);

  PreservedAnalyses run(Function &llvmFunction, FunctionAnalysisManager &fam);

  std::map<Instruction *, std::string> nameAllLoadStores(Function &f);
};

std::map<Instruction *, std::string>
MemDepAnalysisPass::nameAllLoadStores(Function &f) {
  llvm::LLVMContext &context = f.getContext();

  std::map<Instruction *, std::string> nameMapping;

  for (llvm::BasicBlock &bb : f) {
    for (llvm::Instruction &instr : bb) {
      if (llvm::LoadInst *loadInstr = llvm::dyn_cast<llvm::LoadInst>(&instr)) {

        std::string name = "load" + std::to_string(memCount);

        // Create a metadata string
        llvm::MDString *mdStr = llvm::MDString::get(context, name);

        // Create an MDNode containing the MDString
        // MDNode::get takes a context and an arrayref of llvm::Value*
        llvm::MDNode *md = llvm::MDNode::get(context, mdStr);

        loadInstr->setMetadata(dynamatic::NameAnalysis::ATTR_NAME, md);
        nameMapping[&instr] = name;
        memCount++;
      } else if (llvm::StoreInst *storeInstr =
                     llvm::dyn_cast<llvm::StoreInst>(&instr)) {

        std::string name = "store" + std::to_string(memCount);

        // Create a metadata string
        llvm::MDString *mdStr = llvm::MDString::get(context, name);

        // Create an MDNode containing the MDString
        llvm::MDNode *md = llvm::MDNode::get(context, mdStr);

        storeInstr->setMetadata(dynamatic::NameAnalysis::ATTR_NAME, md);
        nameMapping[&instr] = name;
        memCount++;
      }
    }
  }
  return nameMapping;
}

void MemDepAnalysisPass::processScop(Scop &scop, DependenceMatrix &depMatrix,
                                     AAManager::Result &aliasAnalysis) {

  ScopAnalysisInfo meta(scop);

  for (auto &stmt : scop) {
    if (!hasMemoryReadOrWrite(stmt))
      continue;

    meta.addScopStmt(stmt);
  }

  meta.refineDependences(depMatrix, aliasAnalysis);
}

/// \brief: Turns one dependence reported by LLVM's DependenceAnalysis into a
/// matrix state.
///
/// The analysis reports (source, destination, iteration-distance), meaning the
/// source in iteration i has to go before the destination in iteration
/// i + distance. Example: (ld, st, 1) means the ld in iteration i has to go
/// before the st in iteration i + 1.
///
/// `dep` is null when the analysis reports no dependence.
DependenceState toDependenceState(const std::unique_ptr<Dependence> &dep,
                                  Instruction *srcAccess,
                                  Instruction *dstAccess) {
  // No dependence reported at all is a proof that the two never conflict.
  if (!dep)
    return DependenceState::provenFalse();

  unsigned loopDepth = dep->getLevels();
  // NOTE: this is only the innermost entry of the distance vector, i.e., the
  // distance in the innermost loop that the two accesses share.
  std::optional<int64_t> distance = getDistance(dep.get());

  // When no distance is available (example: histogram)
  //
  //   void histogram(in_int_t feature[1000], in_float_t weight[1000],
  //                  inout_float_t hist[1000], in_int_t n) {
  //     for (int i = 0; i < n; ++i) {
  //       int m = feature[i];
  //       float wt = weight[i];
  //       float x = hist[m];     // <--- LD
  //       hist[m + 3] = x + wt;  // <--- ST
  //     }
  //   }
  //
  // the compiler knows the source has to go before the destination in the
  // inner-most loop, but cannot say by how much (it depends on m).
  // Fall back to unknown, as some further pass might find exact distances
  if (!distance)
    return DependenceState::unknown();

  // A negative direction means that the destination accesses the address in an
  // earlier iteration than the source. For example, in
  //
  //   for (int i = 0; i < n - 1; i++)
  //     a[i] = c * a[i + 1];
  //
  // the load in iteration i reads the address that the store writes in
  // iteration i + 1. The analysis reports (ld, st, 1), a real WAR dependence,
  // but also (st, ld, -1). The latter is the same dependence seen from the
  // other side. It already has its own entry in the matrix, so we rule it out
  // here.
  //
  // isDirectionNegative() looks at the whole direction vector, and not only at
  // the innermost entry: it skips the leading `=` levels and reports whether
  // the first level that differs runs backwards.
  if (dep->isDirectionNegative())
    return DependenceState::provenFalse();

  // `distance` is only the innermost entry of the distance vector. For
  //
  //   for (i) for (j) a[i][j] = a[i-1][j+2];
  //
  // the vector of the RAW dependence is [1 -2], so `distance` is -2. The check
  // above did not return, because the first level that differs (i, with 1)
  // runs forward: the dependence is real, and carried by the outer loop i.
  //
  // In general, a negative `distance` at this point means that some outer level
  // carries the dependence. The distance that matters is the one of that outer
  // level, which we do not report, so stay conservative.
  if (*distance < 0) {
    // NOTE: the direction of an outer level can also be unknown (`*`), so we
    // can only check that it may be positive, not that it definitely is.
    assert(llvm::any_of(llvm::seq(1u, loopDepth),
                        [&](unsigned level) {
                          return (dep->getDirection(level) &
                                  Dependence::DVEntry::LT) != 0;
                        }) &&
           "a negative innermost distance must be carried by an outer level");
    return DependenceState::unknown();
  }

  // At distance 0 the analysis tests positive in both directions, e.g. for
  //
  //   for (int i = 0; i < n; i++)
  //     a[i] = a[i] + 5;
  //
  // it reports both (RAW, 0) and (WAR, 0). Only the one that matches program
  // order is real; the other asks for an order the same iteration never
  // needs.
  //
  // This only holds when the conflict really is confined to one iteration.
  // `distance` is the entry for the innermost common loop, so an outer
  // level can still carry it. In bicg,
  //
  //   for (i) for (j) s[j] = s[j] + r[i] * val;
  //
  // the vector is [S 0]: distance 0 in j
  // Requiring every outer level to be `=` rules that out.
  if (*distance == 0 && !srcAccess->comesBefore(dstAccess)) {
    bool outerLevelsAllEqual = true;
    for (unsigned level = 1; level < loopDepth; ++level)
      if (dep->getDirection(level) != Dependence::DVEntry::EQ)
        outerLevelsAllEqual = false;
    if (outerLevelsAllEqual)
      return DependenceState::provenFalse();

    // An outer level carries the dependence, so it is real. The distance we
    // hold is the innermost one, which is not the distance that carries it,
    // so report the edge without a distance we cannot stand behind.
    return DependenceState::unknown();
  }

  return DependenceState::provenTrue(loopDepth, *distance);
}

// This flow currently only supports the dependence analysis within one BB and
// the inner-most loops in all loop nests
void MemDepAnalysisPass::refineWithDependenceAnalysis(
    Function &llvmFunction, FunctionAnalysisManager &fam,
    DependenceMatrix &depMatrix) {

  // This analysis has never looked at main, where a memcpy (or any other
  // call touching memory more than once) trips it up. Leaving its entries
  // untouched costs nothing: main is not lowered to hardware, and whatever
  // stays unknown is reported conservatively anyway.
  if (llvmFunction.getName() == "main")
    return;

  auto &dependenceAnalysis = fam.getResult<DependenceAnalysis>(llvmFunction);

  for (auto [srcAccess, dstAccess] : depMatrix.getUnknownDependences()) {
    // Pairs spanning two basic blocks are out of this flow's scope. They stay
    // unknown and are reported conservatively.
    if (srcAccess->getParent() != dstAccess->getParent())
      continue;

    std::unique_ptr<Dependence> dep =
        dependenceAnalysis.depends(/* source */ srcAccess,
                                   /* destination */ dstAccess, true);

    DependenceState state = toDependenceState(dep, srcAccess, dstAccess);
    depMatrix.setState(srcAccess, dstAccess, state);
  }
}

/// \brief: Refines `depMatrix` with the analysis inherited from the legacy
/// Dynamatic: Polly's polyhedral intersection of access relations, guided by
/// the GIID dataflow checks.
///
/// An access that no Scop covers is never touched, so its entries stay
/// unknown and are reported conservatively.
void MemDepAnalysisPass::refineWithPollyAnalysis(Function &llvmFunction,
                                                 FunctionAnalysisManager &fam,
                                                 DependenceMatrix &depMatrix) {

  auto &regionInfoAnalysis = fam.getResult<RegionInfoAnalysis>(llvmFunction);

  // Polly builds the scop of a region on demand, from its scop detection
  ScopInfo scopInfoAnalysis(
      llvmFunction.getDataLayout(), fam.getResult<ScopAnalysis>(llvmFunction),
      fam.getResult<ScalarEvolutionAnalysis>(llvmFunction),
      fam.getResult<LoopAnalysis>(llvmFunction),
      fam.getResult<AAManager>(llvmFunction),
      fam.getResult<DominatorTreeAnalysis>(llvmFunction),
      fam.getResult<AssumptionAnalysis>(llvmFunction),
      fam.getResult<OptimizationRemarkEmitterAnalysis>(llvmFunction));

  auto &aliasAnalysis = fam.getResult<AAManager>(llvmFunction);

  std::deque<Region *> regionQueue;
  getAllRegions(*regionInfoAnalysis.getTopLevelRegion(), regionQueue);

  for (Region *region : regionQueue) {
    // Polly builds scops on demand, including scops without any statement
    Scop *scop = scopInfoAnalysis.getScop(region);
    if (scop && !scop->isEmpty())
      processScop(*scop, depMatrix, aliasAnalysis);
  }
}

PreservedAnalyses MemDepAnalysisPass::run(Function &llvmFunction,
                                          FunctionAnalysisManager &fam) {
  // The analysis only computes the dependencies of loads and stores. A memory
  // intrinsic (memset, memcpy, or memmove) accesses memory as well, so the
  // accesses that depend on it would silently miss a dependency. The test bench
  // ("main") is not synthesized, and clang initializes its arrays with memory
  // intrinsics.
  //
  // NOTE: "test_bench" is exempted specifically for hls-fuzzer, whose programs
  // put the test bench in a function of that name instead of in "main".
  StringRef functionName = llvmFunction.getName();
  if (functionName != "main" && functionName != "test_bench") {
    for (Instruction &inst : instructions(llvmFunction)) {
      if (isa<MemIntrinsic>(inst)) {
        llvm::errs() << "Unsupported instruction in function '"
                     << llvmFunction.getName() << "': " << inst << "\n";
        llvm::report_fatal_error(
            "memory dependency analysis does not support memory intrinsics");
      }
    }
  }

  llvm::LLVMContext &ctx = llvmFunction.getContext();

  auto nameMapping = nameAllLoadStores(llvmFunction);

  // The state of every ordered pair of memory accesses in the function. Every
  // entry starts out `Unknown`; each refinement below narrows the entries it
  // can prove, and whatever is still `Unknown` at the end is conservatively
  // treated as a real dependence.
  DependenceMatrix depMatrix(collectMemoryAccesses(llvmFunction));

  // Rule out the pairs that cannot be a dependence in the first place. These
  // are not analysis results. The order matters: see the note on
  // removeUnequalBase, which must come last of the three.
  removeEqual(depMatrix);
  removeRAR(depMatrix);
  removeUnequalBase(depMatrix);

  removeSucceedingPredecessor(depMatrix);
  removeNonAliasing(depMatrix, fam.getResult<AAManager>(llvmFunction),
                    fam.getResult<LoopAnalysis>(llvmFunction));

  refineWithDependenceAnalysis(llvmFunction, fam, depMatrix);
  refineWithPollyAnalysis(llvmFunction, fam, depMatrix);

  LLVM_DEBUG(depMatrix.print(llvm::dbgs()););

  // Group the edges by source access and serialize them onto the LLVM
  // instructions, where translate-llvm-to-std picks them up and turns them
  // into handshake::MemDependenceArrayAttr.
  for (auto [srcAccess, deps] : depMatrix.toDependencyMap(nameMapping)) {
    deps.toLLVMMetaDataNode(ctx, srcAccess);
  }

  return PreservedAnalyses::all();
}
} // namespace

// Register the pass for opt-style loading
// plugin:
// https://stackoverflow.com/questions/51474188/using-shared-object-so-by-command-opt-in-llvm
extern "C" ::llvm::PassPluginLibraryInfo LLVM_ATTRIBUTE_WEAK
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "MemDepAnalysis", LLVM_VERSION_STRING,
          [](PassBuilder &pb) {
            // The pass builds Polly's scop information from its scop detection
            pb.registerAnalysisRegistrationCallback(
                [](FunctionAnalysisManager &fam) {
                  fam.registerPass([] { return ScopAnalysis(); });
                });
            pb.registerPipelineParsingCallback(
                [](StringRef name, FunctionPassManager &fpm,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (name == "mem-dep-analysis") {
                    fpm.addPass(MemDepAnalysisPass());
                    return true;
                  }
                  return false;
                });
          }};
}
