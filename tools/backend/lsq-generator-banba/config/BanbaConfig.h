#ifndef BANBA_CONFIG_H
#define BANBA_CONFIG_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

// The declaration of the dialect, generated from BanbaConfig.td
#include "BanbaConfigDialect.h.inc"

namespace banba_config {
// The name from MLIR that the generated code of the attribute
// uses without writing its namespace
using mlir::DenseI32ArrayAttr;
} // namespace banba_config

// The declaration of the dialect's attribute, generated from BanbaConfig.td
#define GET_ATTRDEF_CLASSES
#include "BanbaConfigAttrs.h.inc"

#endif // BANBA_CONFIG_H
