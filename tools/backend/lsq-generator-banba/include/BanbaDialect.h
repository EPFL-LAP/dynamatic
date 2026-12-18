#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H

#include "BanbaConfig.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

// The declaration of the dialect, generated from Banba.td
#include "BanbaDialect.h.inc"

namespace banba {
using banba_config::ArchConfigAttr;
using banba_config::KernelConfigAttr;
using llvm::SmallVector;
using mlir::Type;
using mlir::Value;
using mlir::OpTrait::TraitBase;
} // namespace banba

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H
