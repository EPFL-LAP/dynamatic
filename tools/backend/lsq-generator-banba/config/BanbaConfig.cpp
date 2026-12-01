#include "BanbaConfig.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace banba_config;

// The definition of the dialect, generated from BanbaConfig.td
#include "BanbaConfigDialect.cpp.inc"

// The definition of the dialect's attribute, generated from BanbaConfig.td
#define GET_ATTRDEF_CLASSES
#include "BanbaConfigAttrs.cpp.inc"

void BanbaConfigDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "BanbaConfigAttrs.cpp.inc"
      >();
}
