#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_LOWERTOHW_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_LOWERTOHW_H

#include "mlir/IR/BuiltinOps.h"

namespace banba {

/// Converts each Banba operation in a module into a hw.module,
/// so that CIRCT can export the module as SystemVerilog.
///
/// - 'modOp' is the module.
/// - 'rtlUnitName' is the name of the RTL unit of the LSQ,
///   e.g. "handshake_lsq_lsq1".
void lowerToHw(mlir::ModuleOp modOp, llvm::StringRef rtlUnitName);

} // namespace banba

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_LOWERTOHW_H
