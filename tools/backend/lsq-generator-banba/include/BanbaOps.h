#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBAOPS_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBAOPS_H

#include "BanbaDialect.h"
#include "BanbaDrivers.h"
#include "BanbaInterfaces.h"
#include "BanbaTypes.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/RegionKindInterface.h"

// The declaration of the operations of the dialect, generated from Banba.td
#define GET_OP_CLASSES
#include "Banba.h.inc"

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBAOPS_H
