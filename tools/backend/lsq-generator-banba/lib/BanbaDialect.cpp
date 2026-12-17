#include "BanbaDialect.h"
#include "BanbaOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace banba;

// The definition of the dialect, generated from Banba.td
#include "BanbaDialect.cpp.inc"

// The definition of the interfaces of the dialect,
// generated from BanbaInterfaces.td
#include "BanbaInterfaces.cpp.inc"

void BanbaDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Banba.cpp.inc"
      >();
}

// The definition of the operations of the dialect, generated from Banba.td
#define GET_OP_CLASSES
#include "Banba.cpp.inc"
