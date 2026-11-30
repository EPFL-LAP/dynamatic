//===- CFDFCGraphViews.h - Filtered views of a CFDFC graph ------*- C++ -*-===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares a view of a CFDFC that hides some of its units and channels,
// together with an llvm::GraphTraits specialization so that LLVM graph
// algorithms (e.g., llvm::scc_iterator) can walk it.
//
//===----------------------------------------------------------------------===//

#ifndef DYNAMATIC_TRANSFORMS_BUFFERPLACEMENT_CFDFCGRAPHVIEWS_H
#define DYNAMATIC_TRANSFORMS_BUFFERPLACEMENT_CFDFCGRAPHVIEWS_H

#include "dynamatic/Transforms/BufferPlacement/Utils/CFDFC.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/iterator.h"
#include <functional>

namespace dynamatic {
namespace buffer {

/// A view of a CFDFC that hides the units and channels rejected by its
/// filters. A hidden unit also hides all channels entering or leaving it. The
/// ghost entry unit is always part of the view, and the filters are never
/// called on it.
class CFDFCView {
public:
  /// Returns whether a unit is part of the view.
  using UnitFilter = std::function<bool(const CFUnit *)>;
  /// Returns whether a channel is part of the view.
  using ChannelFilter = std::function<bool(const CFChannel *)>;

  /// A unit seen through a view. The view is needed to filter the unit's
  /// successors.
  struct Node {
    const CFDFCView *view;
    const CFUnit *unit;

    bool operator==(const Node &other) const {
      return view == other.view && unit == other.unit;
    }
    bool operator!=(const Node &other) const { return !(*this == other); }
  };

  /// Iterates over the successors of a unit that are part of the view, through
  /// channels that are part of the view. Successors are the consumers of the
  /// unit's out channels, except for the ghost entry unit, which has no
  /// channels and whose successors are all units of the CFDFC.
  class SuccIterator
      : public llvm::iterator_facade_base<SuccIterator,
                                          std::forward_iterator_tag, Node,
                                          std::ptrdiff_t, const Node *, Node> {
  public:
    SuccIterator(Node node, size_t idx) : node(node), idx(idx) { skipHidden(); }

    /// Returns the number of out edges of the node's unit in the full CFDFC.
    static size_t getNumEdges(Node node) {
      return isEntry(node) ? node.unit->getSuccessors().size()
                           : node.unit->getOutChannels().size();
    }

    bool operator==(const SuccIterator &other) const {
      return node == other.node && idx == other.idx;
    }

    Node operator*() const { return {node.view, getSuccessor()}; }

    SuccIterator &operator++() {
      ++idx;
      skipHidden();
      return *this;
    }

  private:
    static bool isEntry(Node node) {
      return node.unit == node.view->getCFDFC().getEntryNode();
    }

    /// Returns the successor at `idx` in the full CFDFC.
    const CFUnit *getSuccessor() const {
      if (isEntry(node))
        return node.unit->getSuccessors()[idx];
      return node.unit->getOutChannels()[idx]->getDst();
    }

    /// Returns whether the edge at `idx` and its successor are in the view.
    bool isVisible() const {
      if (!isEntry(node) && !node.view->keeps(node.unit->getOutChannels()[idx]))
        return false;
      return node.view->keeps(getSuccessor());
    }

    /// Moves `idx` forward until it points to a visible edge, or to the end.
    void skipHidden() {
      size_t numEdges = getNumEdges(node);
      while (idx < numEdges && !isVisible())
        ++idx;
    }

    Node node;
    size_t idx;
  };

  /// Builds a view of the CFDFC. A null filter keeps everything.
  explicit CFDFCView(const CFDFC &cfdfc, UnitFilter keepUnit = nullptr,
                     ChannelFilter keepChannel = nullptr)
      : cfdfc(cfdfc), keepUnit(std::move(keepUnit)),
        keepChannel(std::move(keepChannel)) {}

  const CFDFC &getCFDFC() const { return cfdfc; }

  /// Returns whether the unit is part of the view.
  bool keeps(const CFUnit *unit) const { return !keepUnit || keepUnit(unit); }

  /// Returns whether the channel is part of the view.
  bool keeps(const CFChannel *channel) const {
    return !keepChannel || keepChannel(channel);
  }

  /// Returns the node of the CFDFC's ghost entry unit.
  Node getEntryNode() const { return {this, cfdfc.getEntryNode()}; }

  //===--------------------------------------------------------------------===//
  // ADD YOUR VIEWS HERE
  //===--------------------------------------------------------------------===//

  /// Returns a view of the CFDFC without its backedges.
  static CFDFCView withoutBackedges(const CFDFC &cfdfc) {
    return CFDFCView(cfdfc, nullptr, [](const CFChannel *channel) {
      return !channel->isBackedge();
    });
  }

  //===--------------------------------------------------------------------===//

private:
  const CFDFC &cfdfc;
  UnitFilter keepUnit;
  ChannelFilter keepChannel;
};

} // namespace buffer
} // namespace dynamatic

/// We need to define DenseMapInfo for the {view, unit} pair (stored in Node).
/// We could use a tuple (pair) but that would greatly decrease readability.
namespace llvm {
template <>
struct DenseMapInfo<dynamatic::buffer::CFDFCView::Node> {
  using Node = dynamatic::buffer::CFDFCView::Node;
  using UnitInfo = DenseMapInfo<const dynamatic::buffer::CFUnit *>;

  static Node getEmptyKey() { return {nullptr, UnitInfo::getEmptyKey()}; }
  static Node getTombstoneKey() {
    return {nullptr, UnitInfo::getTombstoneKey()};
  }
  static unsigned getHashValue(const Node &node) {
    return UnitInfo::getHashValue(node.unit);
  }
  static bool isEqual(const Node &lhs, const Node &rhs) { return lhs == rhs; }
};

template <>
struct GraphTraits<const dynamatic::buffer::CFDFCView *> {
  using NodeRef = dynamatic::buffer::CFDFCView::Node;
  using ChildIteratorType = dynamatic::buffer::CFDFCView::SuccIterator;

  static NodeRef getEntryNode(const dynamatic::buffer::CFDFCView *view) {
    return view->getEntryNode();
  }
  static ChildIteratorType child_begin(NodeRef node) {
    return ChildIteratorType(node, 0);
  }
  static ChildIteratorType child_end(NodeRef node) {
    return ChildIteratorType(node, ChildIteratorType::getNumEdges(node));
  }
};
} // namespace llvm

#endif // DYNAMATIC_TRANSFORMS_BUFFERPLACEMENT_CFDFCGRAPHVIEWS_H
