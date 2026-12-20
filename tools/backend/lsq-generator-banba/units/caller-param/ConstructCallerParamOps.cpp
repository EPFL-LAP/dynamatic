#include "BanbaDialect.h"
#include "BanbaSugar.h"

using namespace mlir;
using namespace banba;

LogicalResult WrapSubOp::verify() {
  // A queue with fewer than 2 entries has no pointer to subtract.
  if (getModulo() < 2)
    return emitOpError() << "modulo must be at least 2, got " << getModulo();

  // A pointer of a queue with 'modulo' entries has clog2('modulo') bits.
  unsigned expected = llvm::Log2_32_Ceil(getModulo());

  // We only check 'a':
  // MLIR already checks that 'b' and 'difference' have the type of 'a'.
  if (cast<IntegerType>(getA().getType()).getWidth() != expected)
    return emitOpError() << "a must be clog2(modulo = " << getModulo()
                         << ") = " << expected << " bits";

  return success();
}

void WrapSubOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  std::string moduloLine =
      "Here, the modulo is " + std::to_string(getModulo()) + ".";
  appendToModComment(getOperation(), moduloLine);
}
