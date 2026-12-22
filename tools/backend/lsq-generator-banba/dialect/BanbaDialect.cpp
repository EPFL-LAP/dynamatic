#include "BanbaDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace banba;

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

// The definition of the dialect, generated from Banba.td
#include "BanbaDialect.cpp.inc"

void BanbaDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Banba.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Interfaces
//===----------------------------------------------------------------------===//

// The definition of the interfaces of the dialect, generated from Banba.td
#include "BanbaInterfaces.cpp.inc"

//===----------------------------------------------------------------------===//
// Attributes
//===----------------------------------------------------------------------===//

/// We use the attribute "banba.output_file"
/// to specify the SystemVerilog file to lower a Banba operation into.
static constexpr llvm::StringLiteral outputFileAttrName = "banba.output_file";

std::optional<llvm::StringRef> banba::getOutputFile(mlir::Operation *op) {
  // 'getAttrOfType' returns a null attribute
  // when 'op' has no attribute "banba.output_file".
  auto fileAttr = op->getAttrOfType<mlir::StringAttr>(outputFileAttrName);

  // We return std::nullopt instead of the null attribute, just for clarity.
  if (!fileAttr)
    return std::nullopt;

  return fileAttr.getValue();
}

void banba::setOutputFile(mlir::Operation *op, llvm::StringRef suffix) {
  LsqOp lsqOp = op->getParentOfType<LsqOp>();
  llvm::StringRef lsqName = lsqOp.getKernel().getLsqName();

  std::string file = ("handshake_" + lsqName + "_" + suffix + ".sv").str();

  Builder builder(op->getContext());
  op->setAttr(outputFileAttrName, builder.getStringAttr(file));
}

/// We use the attribute "banba.mod_comment"
/// to specify the comment above the SystemVerilog module of a unit.
static constexpr llvm::StringLiteral modCommentAttrName = "banba.mod_comment";

void banba::setModComment(Operation *op, ArrayRef<StringRef> lines) {
  // 'getStrArrayAttr' makes an array attribute
  // with a string attribute for each line.
  Builder builder(op->getContext());
  op->setAttr(modCommentAttrName, builder.getStrArrayAttr(lines));
}

void banba::setModComment(Operation *op, StringRef line) {
  // An 'ArrayRef' made from 'line' is a list with the one entry 'line'.
  setModComment(op, ArrayRef<StringRef>(line));
}

std::optional<SmallVector<StringRef>> banba::getModComment(Operation *op) {
  // 'getAttrOfType' returns a null attribute
  // when 'op' has no attribute "banba.mod_comment".
  auto linesAttr = op->getAttrOfType<ArrayAttr>(modCommentAttrName);

  // We return std::nullopt instead of the null attribute, just for clarity.
  if (!linesAttr)
    return std::nullopt;

  // 'getAsRange' gives each entry of 'linesAttr' as a string attribute.
  SmallVector<StringRef> lines;
  for (StringAttr line : linesAttr.getAsRange<StringAttr>())
    lines.push_back(line.getValue());

  return lines;
}

void banba::appendToModComment(Operation *op, StringRef line) {
  std::optional<SmallVector<StringRef>> lines = getModComment(op);
  assert(lines && "the operation has no module comment to append to");

  lines->push_back(line);
  setModComment(op, *lines);
}

/// We use the attribute "banba.shared_module"
/// to specify the shared module key of a unit.
static constexpr llvm::StringLiteral sharedModuleAttrName =
    "banba.shared_module";

SharedModuleKey banba::newSharedModuleKey() {
  // With 'static', 'nextKey' keeps its value between calls,
  // so each call returns a different key.
  static SharedModuleKey nextKey = 0;

  return nextKey++;
}

void banba::setSharedModule(Operation *op, SharedModuleKey key) {
  Builder builder(op->getContext());
  op->setAttr(sharedModuleAttrName, builder.getI32IntegerAttr(key));
}

std::optional<SharedModuleKey> banba::getSharedModule(Operation *op) {
  // 'getAttrOfType' returns a null attribute
  // when 'op' has no attribute "banba.shared_module".
  auto keyAttr = op->getAttrOfType<IntegerAttr>(sharedModuleAttrName);

  // We return std::nullopt instead of the null attribute, just for clarity.
  if (!keyAttr)
    return std::nullopt;

  return keyAttr.getInt();
}

//===----------------------------------------------------------------------===//
// Drivers
//===----------------------------------------------------------------------===//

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

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

// The definition of the operations of the dialect, generated from Banba.td
#define GET_OP_CLASSES
#include "Banba.cpp.inc"

// The port names of the operations, generated by banba-tblgen
#include "BanbaPortNames.cpp.inc"
