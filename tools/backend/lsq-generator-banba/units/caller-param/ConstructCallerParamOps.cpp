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

  BanbaValue a = getA();
  BanbaValue b = getB();
  unsigned modulo = getModulo();

  BanbaValue difference = a - b;

  if (llvm::isPowerOf2_32(modulo)) {
    BanbaSugar::comment({"The modulo is a power of two,",
                         "so the subtraction wraps by itself."});

    driveDifference(difference);
  } else {
    BanbaSugar::comment(
        {"The modulo is not a power of two,",
         "so a - b is correct only when a is not smaller than b.",
         "When a is smaller than b,",
         "the modulo is added before b is subtracted."});

    BanbaValue aIsLargerOrEqual = a >= b;

    BanbaValue moduloConstant(modulo, llvm::Log2_32_Ceil(modulo));
    BanbaValue borrowedDifference = (moduloConstant + a) - b;

    driveDifference(
        BanbaSugar::select(aIsLargerOrEqual, difference, borrowedDifference));
  }
}
