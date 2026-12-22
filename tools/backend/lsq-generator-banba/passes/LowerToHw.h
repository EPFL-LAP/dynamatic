#ifndef BANBA_LOWERTOHW_H
#define BANBA_LOWERTOHW_H

#include "mlir/IR/BuiltinOps.h"

namespace banba {

/// Converts each Banba operation in a module into a hw.module,
/// so that CIRCT can export the module as SystemVerilog.
///
/// - 'modOp' is the module.
/// - 'lsqName' is the name of the LSQ, e.g. "lsq1".
void lowerToHw(mlir::ModuleOp modOp, llvm::StringRef lsqName);

} // namespace banba

#endif // BANBA_LOWERTOHW_H
