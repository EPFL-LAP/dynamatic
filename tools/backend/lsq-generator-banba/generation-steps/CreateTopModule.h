#ifndef BANBA_CREATETOPMODULE_H
#define BANBA_CREATETOPMODULE_H

#include "BanbaConfig.h"
#include "mlir/IR/BuiltinOps.h"

namespace banba {

/// Creates an MLIR module, and creates the top hw.module of the LSQ inside it.
/// The top hw.module becomes the RTL unit that Dynamatic instantiates,
/// and contains the LSQ operation, the BramHandshake unit,
/// and (possibly) the MemoryControlFsm unit.
///
/// - 'archConfig' and 'kernelConfig' are the two configs of the LSQ.
///
/// Returns the MLIR module.
mlir::OwningOpRef<mlir::ModuleOp>
createTopModule(banba_config::ArchConfigAttr archConfig,
                banba_config::KernelConfigAttr kernelConfig);

} // namespace banba

#endif // BANBA_CREATETOPMODULE_H
