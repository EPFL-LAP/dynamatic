#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBAATTRIBUTES_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBAATTRIBUTES_H

#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringRef.h"
#include <optional>

namespace banba {

/// Returns the SystemVerilog file
/// that the attribute "banba.output_file" of a Banba operation specifies.
///
/// - 'op' is the Banba operation.
/// - Without the attribute "banba.output_file" on 'op',
///   the result is std::nullopt.
std::optional<llvm::StringRef> getOutputFile(mlir::Operation *op);

} // namespace banba

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBAATTRIBUTES_H
