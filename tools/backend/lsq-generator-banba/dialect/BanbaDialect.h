#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H

#include "BanbaConfig.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

// The declaration of the dialect, generated from Banba.td
#include "BanbaDialect.h.inc"

// The declaration of the operations of the dialect, generated from Banba.td
#define GET_OP_CLASSES
#include "Banba.h.inc"

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H
