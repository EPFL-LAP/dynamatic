#include "BanbaAttributes.h"
#include "mlir/IR/BuiltinAttributes.h"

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
