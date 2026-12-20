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

void OrReduceOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  assert(!getInputs().empty() && "cannot reduce an empty list");

  // With one input, there is nothing to OR.
  if (getInputs().size() == 1) {
    driveReduced(getInputs().front());
    return;
  }

  // We OR integers: an array is cast to an integer here,
  // and the result is cast back to the type of the array at the end.
  SmallVector<Value> inputs;
  for (Value input : getInputs())
    inputs.push_back(BanbaSugar::castToInt(input));

  // Each round ORs pairs of 'inputs' into 'outputs',
  // and 'outputs' is the 'inputs' of the next round.
  // - The first round has as many outputs as the largest power of two
  //   that is smaller than the number of inputs.
  //   e.g. 14 inputs become 8 outputs
  // - Each later round has half as many outputs.
  unsigned numOutputs = llvm::bit_floor(inputs.size() - 1);

  while (true) {
    SmallVector<Value> outputs(numOutputs);

    // A round with fewer inputs than twice its outputs
    // passes some inputs on without an OR.
    // e.g. 14 inputs to 8 outputs: 6 ORs, and 2 inputs passed on
    unsigned numOrs = inputs.size() - numOutputs;

    for (unsigned i = 0; i < numOrs; ++i)
      outputs[i] = BanbaValue(inputs[i]) | BanbaValue(inputs[i + numOutputs]);

    for (unsigned i = numOrs; i < numOutputs; ++i)
      outputs[i] = inputs[i];

    if (numOutputs == 1) {
      driveReduced(BanbaSugar::castTo(outputs.front(), getReduced().getType()));
      return;
    }

    inputs = outputs;
    numOutputs /= 2;
  }
}

LogicalResult OneHotMuxOp::verify() {
  auto inputsType = cast<circt::hw::ArrayType>(getInputs().getType());
  unsigned numElements = inputsType.getNumElements();

  unsigned numSelectBits =
      cast<IntegerType>(getOneHotSel().getType()).getWidth();

  if (numSelectBits != numElements)
    return emitOpError() << "one_hot_sel has " << numSelectBits
                         << " bits, but inputs has " << numElements
                         << " elements";

  return success();
}

void OneHotMuxOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue oneHotSel = getOneHotSel();
  BanbaValue inputs = getInputs();

  auto inputsType = cast<circt::hw::ArrayType>(getInputs().getType());
  unsigned numElements = inputsType.getNumElements();
  unsigned elementWidth = circt::hw::getBitWidth(inputsType.getElementType());

  BanbaValue zero(0, elementWidth);

  // We mask each element with its bit of the select:
  // the element when the bit is 1, and zero when the bit is 0.
  // The select is one-hot, so at most one masked element is not zero,
  // and the OR of the masked elements is the selected element.
  SmallVector<Value> maskedElements;
  for (unsigned i = 0; i < numElements; ++i)
    maskedElements.push_back(BanbaSugar::select(oneHotSel[i], inputs[i], zero));

  // With one element, there is nothing to OR,
  // and we do not create an OrReduceOp.
  if (numElements == 1) {
    driveSelected(maskedElements[0]);
    return;
  }

  OrReduceOp orReduce = BanbaSugar::createOp<OrReduceOp>(maskedElements);
  driveSelected(orReduce.getReduced());
}
