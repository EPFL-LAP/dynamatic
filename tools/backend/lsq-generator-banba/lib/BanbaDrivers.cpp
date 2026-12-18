#include "BanbaDrivers.h"
#include "BanbaOps.h"

using namespace mlir;
using namespace banba;

void banba::driveOperand(Operation *op, unsigned index, Value value) {
  // 'placeholder' is the value at input number 'index' of 'op'.
  // 'placeholderOp' is the banba.placeholder that creates 'placeholder'.
  Value placeholder = op->getOperand(index);
  Operation *placeholderOp = placeholder.getDefiningOp();
  assert(placeholderOp && isa<PlaceholderOp>(placeholderOp) &&
         "the input is already driven");

  // Each operation that uses 'placeholder' now uses 'value'.
  // - 'op' uses 'placeholder' as input number 'index'.
  // - An operation inside 'op' may also use 'placeholder'.
  // 'placeholderOp' is then unused, so we erase 'placeholderOp'.
  placeholder.replaceAllUsesWith(value);
  placeholderOp->erase();
}

void banba::driveResult(Operation *op, unsigned index, Value value) {
  // 'banbaOutput' is the banba.output that ends the block of 'op'.
  // Input number 'index' of 'banbaOutput' is output number 'index' of 'op'.
  Operation *banbaOutput = op->getRegion(0).front().getTerminator();

  // 'placeholderOp' is the banba.placeholder
  // at input number 'index' of 'banbaOutput'.
  Operation *placeholderOp = banbaOutput->getOperand(index).getDefiningOp();
  assert(placeholderOp && isa<PlaceholderOp>(placeholderOp) &&
         "the output is already driven");

  // Input number 'index' of 'banbaOutput' becomes 'value'.
  // 'placeholderOp' is then unused, so we erase 'placeholderOp'.
  banbaOutput->setOperand(index, value);
  placeholderOp->erase();
}
