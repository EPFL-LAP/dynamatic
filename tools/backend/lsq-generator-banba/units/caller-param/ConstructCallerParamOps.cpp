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

LogicalResult WrapAddOp::verify() {
  // A queue with fewer than 2 entries has no pointer to add to.
  if (getModulo() < 2)
    return emitOpError() << "modulo must be at least 2, got " << getModulo();

  // A pointer of a queue with 'modulo' entries has clog2('modulo') bits.
  unsigned expected = llvm::Log2_32_Ceil(getModulo());

  // We only check 'a':
  // MLIR already checks that 'b' and 'sum' have the type of 'a'.
  if (cast<IntegerType>(getA().getType()).getWidth() != expected)
    return emitOpError() << "a must be clog2(modulo = " << getModulo()
                         << ") = " << expected << " bits";

  return success();
}

void WrapAddOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  std::string moduloLine =
      "Here, the modulo is " + std::to_string(getModulo()) + ".";
  appendToModComment(getOperation(), moduloLine);

  BanbaValue a = getA();
  BanbaValue b = getB();
  unsigned modulo = getModulo();

  if (llvm::isPowerOf2_32(modulo)) {
    BanbaSugar::comment(
        {"The modulo is a power of two,", "so the addition wraps by itself."});

    driveSum(a + b);
  } else {
    BanbaSugar::comment(
        {"The modulo is not a power of two.",
         "a + b can need one more bit than a pointer,",
         "so a and b are extended by one bit before the addition.",
         "If a + b is larger than or equal to the modulo,",
         "the sum is a + b - modulo."});

    unsigned bitwidth = llvm::Log2_32_Ceil(modulo);

    BanbaValue wideSum =
        BanbaSugar::zext(a, bitwidth + 1) + BanbaSugar::zext(b, bitwidth + 1);

    BanbaValue moduloConstant(modulo, bitwidth + 1);
    BanbaValue wraps = wideSum >= moduloConstant;

    BanbaValue wideResult =
        BanbaSugar::select(wraps, wideSum - moduloConstant, wideSum);

    driveSum(BanbaSugar::trunc(wideResult, bitwidth));
  }
}

LogicalResult WrapAddConstOp::verify() {
  // A queue with fewer than 2 entries has no pointer to add to.
  if (getModulo() < 2)
    return emitOpError() << "modulo must be at least 2, got " << getModulo();

  // A constant of 'modulo' or more is a full turn of the queue or more.
  if (getConstant() >= getModulo())
    return emitOpError() << "constant " << getConstant()
                         << " must be smaller than modulo " << getModulo();

  // A pointer of a queue with 'modulo' entries has clog2('modulo') bits.
  unsigned expected = llvm::Log2_32_Ceil(getModulo());

  // We only check 'a':
  // MLIR already checks that 'sum' has the type of 'a'.
  if (cast<IntegerType>(getA().getType()).getWidth() != expected)
    return emitOpError() << "a must be clog2(modulo = " << getModulo()
                         << ") = " << expected << " bits";

  return success();
}

void WrapAddConstOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  std::string constantLine =
      "Here, the constant is " + std::to_string(getConstant()) + ".";
  appendToModComment(getOperation(), constantLine);

  std::string moduloLine =
      "And the modulo is " + std::to_string(getModulo()) + ".";
  appendToModComment(getOperation(), moduloLine);

  BanbaValue a = getA();
  unsigned constant = getConstant();
  unsigned modulo = getModulo();
  unsigned bitwidth = llvm::Log2_32_Ceil(modulo);

  BanbaValue sum = a + BanbaValue(constant, bitwidth);

  if (llvm::isPowerOf2_32(modulo)) {
    BanbaSugar::comment(
        {"The modulo is a power of two,", "so the addition wraps by itself."});

    driveSum(sum);
  } else {
    BanbaSugar::comment(
        {"The modulo is not a power of two.",
         "If a + constant is smaller than the modulo, the sum is a + constant.",
         "If a + constant is larger than or equal to the modulo,",
         "the sum is a + constant - modulo.",
         "Since both the constant and the modulo are constants,",
         "we calculate modulo - constant in advance,",
         "and then act based on the value of a directly:",
         "if a >= modulo - constant, the sum is a - (modulo - constant)."});

    BanbaValue wrapThreshold(modulo - constant, bitwidth);
    BanbaValue wraps = a >= wrapThreshold;

    driveSum(BanbaSugar::select(wraps, a - wrapThreshold, sum));
  }
}

LogicalResult OrReduceOp::verify() {
  if (getInputs().empty())
    return emitOpError() << "must have at least one input";

  Type firstType = getInputs().front().getType();

  if (getInputs().size() == 1) {
    // With one input, the OR is of the bits of the input.
    if (!isa<IntegerType>(firstType))
      return emitOpError() << "a single input must be an integer";

    if (getReduced().getType() != IntegerType::get(getContext(), 1))
      return emitOpError() << "with a single input, reduced must be 1 bit";
  } else {
    // With a list of inputs, the OR is of the inputs with each other.
    for (Value input : getInputs())
      if (input.getType() != firstType)
        return emitOpError() << "the inputs of a list must have one type";

    if (getReduced().getType() != firstType)
      return emitOpError() << "reduced must have the type of the inputs";
  }

  return success();
}

/// Creates the OR of 'values' with each other, as a balanced binary tree.
/// - Each round ORs pairs of 'inputs' into 'outputs',
///   and 'outputs' is the 'inputs' of the next round.
/// - The first round has as many outputs as the largest power of two
///   that is smaller than the number of inputs.
///   e.g. 14 inputs become 8 outputs
/// - Each later round has half as many outputs.
/// - The rounds end when one value is left.
///   With one value in 'values', there is no round.
static BanbaValue createOrTree(ArrayRef<Value> values) {
  SmallVector<Value> inputs(values.begin(), values.end());
  unsigned numOutputs = llvm::bit_floor(inputs.size() - 1);

  while (inputs.size() > 1) {
    SmallVector<Value> outputs(numOutputs);

    // A round with fewer inputs than twice its outputs
    // passes some inputs on without an OR.
    // e.g. 14 inputs to 8 outputs: 6 ORs, and 2 inputs passed on
    unsigned numOrs = inputs.size() - numOutputs;

    for (unsigned i = 0; i < numOrs; ++i)
      outputs[i] = BanbaValue(inputs[i]) | BanbaValue(inputs[i + numOutputs]);

    for (unsigned i = numOrs; i < numOutputs; ++i)
      outputs[i] = inputs[i];

    inputs = outputs;
    numOutputs /= 2;
  }

  return inputs.front();
}

void OrReduceOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  if (getInputs().size() == 1) {
    // The operation has one input, which is an integer.
    // We OR the bits of the integer with each other.
    Value input = getInputs().front();
    unsigned bitwidth = input.getType().getIntOrFloatBitWidth();

    SmallVector<Value> bits;
    for (unsigned i = 0; i < bitwidth; ++i)
      bits.push_back(BanbaValue(input)[i]);

    driveReduced(createOrTree(bits));
  } else {
    // The operation has a list of inputs.
    // We OR the inputs with each other.
    // The tree ORs integers: an input that is an array is cast to an integer,
    // and the result is cast back to the type of an input.
    SmallVector<Value> integers;
    for (Value input : getInputs())
      integers.push_back(BanbaSugar::castToInt(input));

    driveReduced(
        BanbaSugar::castTo(createOrTree(integers), getReduced().getType()));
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

  // 'zero' has the type of an element, to mask an element with.
  // When the elements are arrays, the zero is a cast,
  // and CIRCT puts a cast on a wire of its own, so we name the wire.
  BanbaValue zero = BanbaSugar::zeroValue(inputsType.getElementType());

  if (isa<circt::hw::ArrayType>(inputsType.getElementType()))
    zero = BanbaSugar::createNamedWire(zero, "zero");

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

LogicalResult IntToOneHotOp::verify() {
  unsigned oneHotWidth = cast<IntegerType>(getOneHot().getType()).getWidth();
  unsigned indexWidth = cast<IntegerType>(getIndex().getType()).getWidth();

  // A one-hot value of 1 bit has an index of 0 bits.
  if (oneHotWidth < 2)
    return emitOpError() << "one_hot must have at least 2 bits, got "
                         << oneHotWidth;

  // An index into 'oneHotWidth' values has clog2('oneHotWidth') bits.
  unsigned expected = llvm::Log2_32_Ceil(oneHotWidth);

  if (indexWidth != expected)
    return emitOpError() << "index has " << indexWidth << " bits, but clog2("
                         << oneHotWidth << " bits of one_hot) = " << expected;

  return success();
}

void IntToOneHotOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue index = getIndex();
  unsigned indexWidth = cast<IntegerType>(getIndex().getType()).getWidth();
  unsigned oneHotWidth = cast<IntegerType>(getOneHot().getType()).getWidth();

  SmallVector<Value> bits;
  for (unsigned i = 0; i < oneHotWidth; ++i)
    bits.push_back(index == BanbaValue(i, indexWidth));

  driveOneHot(BanbaSugar::concatToInt(bits));
}

/// Returns the number of positions of a type:
/// the number of bits of an integer,
/// or the number of elements of an array.
static unsigned getNumPositions(Type type) {
  if (auto arrayType = dyn_cast<circt::hw::ArrayType>(type)) {
    return arrayType.getNumElements();
  } else {
    return cast<IntegerType>(type).getWidth();
  }
}

LogicalResult CyclicLeftShiftOp::verify() {
  unsigned numPositions = getNumPositions(getData().getType());

  if (numPositions < 2)
    return emitOpError() << "data must have at least 2 positions, got "
                         << numPositions;

  unsigned expected = llvm::Log2_32_Ceil(numPositions);
  unsigned shiftAmountWidth =
      cast<IntegerType>(getShiftAmount().getType()).getWidth();

  if (shiftAmountWidth != expected)
    return emitOpError() << "shift_amount has " << shiftAmountWidth
                         << " bits, but clog2(" << numPositions
                         << " positions) = " << expected;

  return success();
}

/// Rotates `value` to the left by `distance` positions,
/// where `distance` is known when the circuit is generated.
/// - `upper` is the top `distance` positions of `value`,
///   and `lower` is the other positions.
/// - In the result, `lower` is above `upper`:
///   each position of `lower` moved up by `distance`,
///   and `upper` wrapped around to the bottom.
/// - e.g. with 4 positions and a distance of 1,
///   {3, 2, 1, 0} becomes {2, 1, 0, 3}
/// - An integer is cut with CIRCT comb.extract operations
///   and joined with a CIRCT comb.concat operation.
/// - An array is cut with CIRCT hw.array_slice operations
///   and joined with a CIRCT hw.array_concat operation.
static BanbaValue rotateLeftByConstant(BanbaValue value, unsigned distance) {
  Value mlirValue = value;
  unsigned numPositions = getNumPositions(mlirValue.getType());
  unsigned numLower = numPositions - distance;

  if (isa<circt::hw::ArrayType>(mlirValue.getType())) {
    BanbaValue lower = BanbaSugar::slice(value,     // array
                                         0,         // lowIndex
                                         numLower); // numElements

    BanbaValue upper = BanbaSugar::slice(value,     // array
                                         numLower,  // lowIndex
                                         distance); // numElements

    return BanbaSugar::concatArrays(ArrayRef<Value>{upper, lower});
  } else {
    BanbaValue lower = BanbaSugar::trunc(value, numLower);

    BanbaValue upper = BanbaSugar::extract(value,     // value
                                           numLower,  // lowBit
                                           distance); // bitwidth

    return BanbaSugar::concatToInt(ArrayRef<Value>{upper, lower});
  }
}

void CyclicLeftShiftOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue shiftAmount = getShiftAmount();
  unsigned shiftAmountWidth =
      cast<IntegerType>(getShiftAmount().getType()).getWidth();

  BanbaValue shifted = getData();

  // A barrel shifter: one stage for each bit of 'shift_amount',
  // from the most significant bit to the least significant bit.
  // - The stage of bit n rotates by 2^n positions if bit n is 1,
  //   or performs no rotation if bit n is 0
  //   (i.e. passes through the output of the previous stage).
  // - The stages together rotate by 'shift_amount' positions.
  //   e.g. a shift amount of 5 = 4 + 1 rotates by 4, then by 1
  // - Each stage has a named wire, 'shift_<2^n>'.
  for (int bit = shiftAmountWidth - 1; bit >= 0; --bit) {
    unsigned distance = 1u << bit;

    BanbaValue rotated = rotateLeftByConstant(shifted, distance);

    std::string name = "shift_" + std::to_string(distance);
    shifted = BanbaSugar::createNamedWire(
        BanbaSugar::select(shiftAmount[bit], rotated, shifted), name);
  }

  driveShifted(shifted);
}

void CyclicPriorityMaskingOp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue input = getInput();
  BanbaValue headOneHot = getHeadOneHot();
  unsigned bitwidth = cast<IntegerType>(getInput().getType()).getWidth();

  BanbaSugar::comment("concat the input with itself");
  BanbaValue doubled = BanbaSugar::createNamedWire(
      BanbaSugar::concatToInt(ArrayRef<Value>{input, input}), "doubled");

  BanbaSugar::comment("zero-extend the one-hot head pointer");
  BanbaValue wideHead = BanbaSugar::createNamedWire(
      BanbaSugar::zext(headOneHot, 2 * bitwidth), "wide_head");

  BanbaSugar::comment("subtract the head pointer from the concat-ed input");
  BanbaValue subtracted =
      BanbaSugar::createNamedWire(doubled - wideHead, "subtracted");

  BanbaSugar::comment(
      "AND the inverted result of the subtraction with the concat-ed input");
  BanbaValue maskedDoubled =
      BanbaSugar::createNamedWire(doubled & ~subtracted, "masked_doubled");

  BanbaSugar::comment("OR the top half and the bottom half");
  BanbaValue low = BanbaSugar::trunc(maskedDoubled, bitwidth);

  BanbaValue high = BanbaSugar::extract(maskedDoubled, // value
                                        bitwidth,      // lowBit
                                        bitwidth);     // bitwidth

  driveMasked(low | high);
}

LogicalResult FifoBreakROp::verify() {
  if (getDepth() < 1)
    return emitOpError() << "depth must be at least 1, got " << getDepth();

  return success();
}

void FifoBreakROp::constructRegion() {
  BanbaSugarScope scope(getOperation());

  setModComment(getOperation(), ModComment);

  BanbaValue ins = getIns();
  BanbaValue insValid = getInsValid();
  BanbaValue outsReady = getOutsReady();

  unsigned bitwidth = cast<IntegerType>(getIns().getType()).getWidth();

  if (getDepth() == 1) {
    BanbaReg occupiedReg = BanbaSugar::createReg(getClk(),         // clk
                                                 getRst(),         // rst
                                                 BanbaValue(0, 1), // resetValue
                                                 "occupied");      // name

    BanbaReg dataReg =
        BanbaSugar::createReg(getClk(),                // clk
                              getRst(),                // rst
                              BanbaValue(0, bitwidth), // resetValue
                              "data");                 // name

    BanbaValue occupied = occupiedReg.getValue();
    BanbaValue data = dataReg.getValue();

    BanbaSugar::comment({"The slot becomes occupied when a token arrives",
                         "and outs_ready is 0.",
                         "The slot stays occupied until outs_ready is 1."});
    occupiedReg.driveNext((insValid | occupied) & ~outsReady);

    BanbaSugar::comment({"ins is stored when the slot is not occupied,",
                         "a token arrives, and outs_ready is 0."});
    BanbaValue store = ~occupied & insValid & ~outsReady;
    dataReg.driveNext(BanbaSugar::select(store, ins, data));

    BanbaSugar::comment(
        {"---- Computing outputs ----",
         "- When the slot is occupied, outs is the stored token.",
         "- When the slot is not occupied, outs is ins."});
    driveOuts(BanbaSugar::select(occupied, data, ins));
    driveOutsValid(insValid | occupied);
    driveInsReady(~occupied);
    driveEmpty(~occupied);
  } else {
    unsigned depth = getDepth();
    unsigned pointerWidth = llvm::Log2_32_Ceil(depth);

    BanbaReg headReg =
        BanbaSugar::createReg(getClk(),                    // clk
                              getRst(),                    // rst
                              BanbaValue(0, pointerWidth), // resetValue
                              "head");                     // name

    BanbaReg tailReg =
        BanbaSugar::createReg(getClk(),                    // clk
                              getRst(),                    // rst
                              BanbaValue(0, pointerWidth), // resetValue
                              "tail");                     // name

    BanbaReg fullReg = BanbaSugar::createReg(getClk(),         // clk
                                             getRst(),         // rst
                                             BanbaValue(0, 1), // resetValue
                                             "full");          // name

    BanbaReg emptyReg = BanbaSugar::createReg(getClk(),         // clk
                                              getRst(),         // rst
                                              BanbaValue(1, 1), // resetValue
                                              "empty");         // name

    BanbaValue head = headReg.getValue();
    BanbaValue tail = tailReg.getValue();
    BanbaValue full = fullReg.getValue();
    BanbaValue empty = emptyReg.getValue();

    BanbaSugar::comment({"When the FIFO is empty and outs_ready is 1,",
                         "ins goes directly to outs,",
                         "and ins is not stored."});
    BanbaValue writeEn = BanbaSugar::createNamedWire(
        insValid & ~full & ~(empty & outsReady), "write_en");

    BanbaValue readEn =
        BanbaSugar::createNamedWire(outsReady & ~empty, "read_en");

    BanbaSugar::comment("---- Updating head and tail pointers ----");
    WrapAddConstOp tailWrapAdd =
        BanbaSugar::createOp<WrapAddConstOp>(tail,   // a
                                             1,      // constant
                                             depth); // modulo

    WrapAddConstOp headWrapAdd =
        BanbaSugar::createOp<WrapAddConstOp>(head,   // a
                                             1,      // constant
                                             depth); // modulo

    BanbaValue tailPlusOne =
        BanbaSugar::createNamedWire(tailWrapAdd.getSum(), "tail_plus_one");
    BanbaValue headPlusOne =
        BanbaSugar::createNamedWire(headWrapAdd.getSum(), "head_plus_one");

    tailReg.driveNext(BanbaSugar::select(writeEn, tailPlusOne, tail));
    headReg.driveNext(BanbaSugar::select(readEn, headPlusOne, head));
    BanbaSugar::comment("---- Finished updating head and tail pointers ----");

    BanbaSugar::comment("---- Updating full and empty ----");
    BanbaValue onlyWrite =
        BanbaSugar::createNamedWire(writeEn & ~readEn, "only_write");
    BanbaValue onlyRead =
        BanbaSugar::createNamedWire(readEn & ~writeEn, "only_read");

    BanbaSugar::comment(
        {"The FIFO becomes full when a token is stored, no token is taken,",
         "and the tail pointer reaches the head pointer."});
    BanbaValue becomesFull = BanbaSugar::createNamedWire(
        onlyWrite & (tailPlusOne == head), "becomes_full");
    BanbaValue staysFull =
        BanbaSugar::createNamedWire(full & ~onlyRead, "stays_full");

    BanbaSugar::comment(
        {"The FIFO becomes empty when a token is taken, no token is stored,",
         "and the head pointer reaches the tail pointer."});
    BanbaValue becomesEmpty = BanbaSugar::createNamedWire(
        onlyRead & (headPlusOne == tail), "becomes_empty");
    BanbaValue staysEmpty =
        BanbaSugar::createNamedWire(empty & ~onlyWrite, "stays_empty");

    fullReg.driveNext(becomesFull | staysFull);
    emptyReg.driveNext(becomesEmpty | staysEmpty);
    BanbaSugar::comment("---- Finished updating full and empty ----");

    BanbaSugar::comment("---- Updating slots ----");

    // The one-hot value of the tail pointer has one bit for each slot.
    Type oneHotType = BanbaSugarScope::getBuilder().getIntegerType(depth);

    // The bit of the slot that the tail pointer points to is 1.
    BanbaValue tailOneHot = BanbaSugar::createNamedWire(
        BanbaSugar::createOp<IntToOneHotOp>(oneHotType, // type of one_hot
                                            tail)       // index
            .getOneHot(),
        "tail_one_hot");

    BanbaSugar::comment(
        {"Each slot is a register.", "- When write_en is 1,",
         "  the slot that the tail pointer points to takes ins.",
         "- A slot keeps its value otherwise."});
    SmallVector<Value> slotValues;
    for (unsigned i = 0; i < depth; ++i) {
      BanbaReg slotReg =
          BanbaSugar::createReg(getClk(),                     // clk
                                getRst(),                     // rst
                                BanbaValue(0, bitwidth),      // resetValue
                                "slot_" + std::to_string(i)); // name

      BanbaValue slotValue = slotReg.getValue();

      slotReg.driveNext(
          BanbaSugar::select(writeEn & tailOneHot[i], ins, slotValue));

      slotValues.push_back(slotValue);
    }
    BanbaSugar::comment("---- Finished updating slots ----");

    BanbaValue slots = BanbaSugar::createNamedWire(
        BanbaSugar::concatToArray(slotValues), "slots");

    // 'valueAtHead' is the value of the slot that the head pointer points to.
    BanbaValue valueAtHead = slots[head];

    BanbaSugar::comment(
        {"---- Computing outputs ----",
         "- When the FIFO is empty, outs is ins.",
         "- When the FIFO is not empty,",
         "  outs is the slot that the head pointer points to."});
    driveOuts(BanbaSugar::select(empty, ins, valueAtHead));
    driveOutsValid(insValid | ~empty);
    driveInsReady(~full);
    driveEmpty(empty);
  }
}
