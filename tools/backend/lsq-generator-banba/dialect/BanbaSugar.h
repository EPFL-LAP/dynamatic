#ifndef BANBA_SUGAR_H
#define BANBA_SUGAR_H

#include "BanbaDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/SV/SVOps.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "mlir/IR/Builders.h"

namespace banba {

/// Banba uses a BanbaSugarScope object to allow the use of syntactic sugar.
/// The scope object contains static getter functions to core MLIR objects,
/// as well as Banba's config attributes,
/// which are needed to convert to the true underlying MLIR code
/// that the sugar implements.
class BanbaSugarScope {
public:
  explicit BanbaSugarScope(mlir::Operation *op)
      : previous(active), builder(op->getContext()), loc(op->getLoc()) {
    // We add the one block of the region of 'op'.
    mlir::Region &body = op->getRegion(0);
    assert(body.empty() && "region already constructed");
    builder.setInsertionPointToStart(&body.emplaceBlock());

    // A placeholder for each output of 'op'.
    SmallVector<Value> placeholders;
    for (Type type : op->getResultTypes())
      placeholders.push_back(
          PlaceholderOp::create(builder, loc, type).getValue());

    // The output operation ends the block.
    mlir::Operation *banbaOutput = OutputOp::create(builder, loc, placeholders);

    // 'builder' creates each later operation above 'banbaOutput'.
    builder.setInsertionPoint(banbaOutput);

    // The LSQ operation holds the two configs.
    auto topModule = op->getParentOfType<circt::hw::HWModuleOp>();
    assert(topModule && "BanbaSugarScope assumes every operation "
                        "is inside a single top hw.module");

    LsqOp lsqOp;
    for (mlir::Operation &topLevelOp : *topModule.getBodyBlock()) {
      if (auto found = llvm::dyn_cast<LsqOp>(&topLevelOp)) {
        assert(!lsqOp &&
               "BanbaSugarScope assumes there is a single LSQ operation "
               "inside the top hw.module");
        lsqOp = found;
      }
    }
    assert(lsqOp && "the top hw.module has no LSQ operation");

    archConfig = lsqOp.getArch();
    kernelConfig = lsqOp.getKernel();

    active = this;
  }

  ~BanbaSugarScope() { active = previous; }

  static mlir::OpBuilder &getBuilder() {
    assert(active && "no BanbaSugarScope has been declared");
    return active->builder;
  }

  static mlir::Location getLoc() {
    assert(active && "no BanbaSugarScope has been declared");
    return active->loc;
  }

  static ArchConfigAttr getArchConfig() {
    assert(active && "no BanbaSugarScope has been declared");
    return active->archConfig;
  }

  static KernelConfigAttr getKernelConfig() {
    assert(active && "no BanbaSugarScope has been declared");
    return active->kernelConfig;
  }

private:
  /// The scope object that the static getter functions read from.
  inline static BanbaSugarScope *active = nullptr;

  /// The scope object that was in use before this one.
  /// The destructor puts 'previous' back in use.
  BanbaSugarScope *previous;

  mlir::OpBuilder builder;
  mlir::Location loc;

  ArchConfigAttr archConfig;
  KernelConfigAttr kernelConfig;
};

/// Banba uses a BanbaValue object
/// to allow the use of syntactic sugar on an MLIR value.
/// A BanbaValue object holds one MLIR value.
/// An MLIR value converts to a BanbaValue object, and back,
/// without an explicit conversion in the code.
class BanbaValue {
public:
  BanbaValue(Value value) : value(value) {}

  /// `BanbaValue x(constant, width)` creates a constant integer
  /// of `width` bits, as a CIRCT hw.constant operation.
  BanbaValue(uint64_t constant, unsigned width)
      : value(circt::hw::ConstantOp::create(
            BanbaSugarScope::getBuilder(), BanbaSugarScope::getLoc(),
            BanbaSugarScope::getBuilder().getIntegerType(width), constant)) {}

  operator Value() const { return value; }

  /// `x[index]` reads one part of a value, at a constant index.
  /// - On an integer, `x[index]` is bit `index`,
  ///   as a CIRCT comb.extract operation.
  /// - On an array, `x[index]` is element `index`,
  ///   as a CIRCT hw.array_get operation.
  /// - On an array with one element, the index would have 0 bits,
  ///   so the array is cast to the type of the element,
  ///   as a CIRCT hw.bitcast operation.
  BanbaValue operator[](unsigned index) const {
    mlir::OpBuilder &builder = BanbaSugarScope::getBuilder();
    mlir::Location loc = BanbaSugarScope::getLoc();

    if (llvm::isa<mlir::IntegerType>(value.getType()))
      return circt::comb::ExtractOp::create(builder, loc, value, index, 1)
          .getResult();

    auto arrayType = llvm::cast<circt::hw::ArrayType>(value.getType());
    unsigned numElements = arrayType.getNumElements();

    if (numElements == 1) {
      assert(index == 0 && "non-zero index into an array with one element");

      return circt::hw::BitcastOp::create(builder, loc,
                                          arrayType.getElementType(), value)
          .getResult();
    }

    BanbaValue indexConstant(index, llvm::Log2_32_Ceil(numElements));

    return circt::hw::ArrayGetOp::create(builder, loc, value, indexConstant)
        .getResult();
  }

  /// `x[index]` reads one part of a value, at a non-constant index.
  /// - On an array, `x[index]` is element `index`,
  ///   as a CIRCT hw.array_get operation.
  ///   `index` must have clog2(number of elements) bits.
  /// - On an integer, `x[index]` is bit `index`,
  ///   as a CIRCT sv.indexed_part_select operation.
  ///   `index` must have clog2(bitwidth of `x`) bits.
  /// - On an array with one element, or an integer with one bit,
  ///   `index` is not read: the result is `x[0]`.
  BanbaValue operator[](BanbaValue index) const {
    mlir::OpBuilder &builder = BanbaSugarScope::getBuilder();
    mlir::Location loc = BanbaSugarScope::getLoc();

    if (auto intType = llvm::dyn_cast<mlir::IntegerType>(value.getType())) {
      if (intType.getWidth() == 1)
        return value;

      return circt::sv::IndexedPartSelectOp::create(builder, loc,
                                                    value, // input
                                                    index, // base
                                                    1)     // width
          .getResult();
    }

    if (llvm::cast<circt::hw::ArrayType>(value.getType()).getNumElements() == 1)
      return (*this)[0];

    return circt::hw::ArrayGetOp::create(builder, loc, value, index)
        .getResult();
  }

private:
  Value value;
};

/// `a & b` creates the AND of two integers, as a CIRCT comb.and operation.
inline BanbaValue operator&(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::AndOp::create(BanbaSugarScope::getBuilder(),
                                    BanbaSugarScope::getLoc(), lhs, rhs)
      .getResult();
}

/// `a | b` creates the OR of two integers, as a CIRCT comb.or operation.
inline BanbaValue operator|(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::OrOp::create(BanbaSugarScope::getBuilder(),
                                   BanbaSugarScope::getLoc(), lhs, rhs)
      .getResult();
}

/// `~a` creates the NOT of an integer: each bit of `a` is inverted.
/// CIRCT has no NOT operation,
/// so the NOT is a CIRCT comb.xor operation of `a` with all ones.
inline BanbaValue operator~(BanbaValue operand) {
  return circt::comb::createOrFoldNot(BanbaSugarScope::getBuilder(),
                                      BanbaSugarScope::getLoc(), operand);
}

/// `a - b` creates the subtraction of two integers,
/// as a CIRCT comb.sub operation.
inline BanbaValue operator-(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::SubOp::create(BanbaSugarScope::getBuilder(),
                                    BanbaSugarScope::getLoc(), lhs, rhs)
      .getResult();
}

/// `a + b` creates the addition of two integers,
/// as a CIRCT comb.add operation.
inline BanbaValue operator+(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::AddOp::create(BanbaSugarScope::getBuilder(),
                                    BanbaSugarScope::getLoc(), lhs, rhs)
      .getResult();
}

/// `a >= b` creates the unsigned comparison of two integers,
/// as a CIRCT comb.icmp operation.
/// The result is 1 bit: 1 when `a` is larger than or equal to `b`.
inline BanbaValue operator>=(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::ICmpOp::create(BanbaSugarScope::getBuilder(),
                                     BanbaSugarScope::getLoc(),
                                     circt::comb::ICmpPredicate::uge, lhs, rhs)
      .getResult();
}

/// `a > b` creates the unsigned comparison of two integers,
/// as a CIRCT comb.icmp operation.
/// The result is 1 bit: 1 when `a` is larger than `b`.
inline BanbaValue operator>(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::ICmpOp::create(BanbaSugarScope::getBuilder(),
                                     BanbaSugarScope::getLoc(),
                                     circt::comb::ICmpPredicate::ugt, lhs, rhs)
      .getResult();
}

/// `a == b` creates the comparison of two integers,
/// as a CIRCT comb.icmp operation.
/// The result is 1 bit: 1 when `a` is equal to `b`.
inline BanbaValue operator==(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::ICmpOp::create(BanbaSugarScope::getBuilder(),
                                     BanbaSugarScope::getLoc(),
                                     circt::comb::ICmpPredicate::eq, lhs, rhs)
      .getResult();
}

/// `a != b` creates the comparison of two integers,
/// as a CIRCT comb.icmp operation.
/// The result is 1 bit: 1 when `a` is not equal to `b`.
inline BanbaValue operator!=(BanbaValue lhs, BanbaValue rhs) {
  return circt::comb::ICmpOp::create(BanbaSugarScope::getBuilder(),
                                     BanbaSugarScope::getLoc(),
                                     circt::comb::ICmpPredicate::ne, lhs, rhs)
      .getResult();
}

namespace BanbaSugar {

/// The default CIRCT rules can result in opaque wire names,
/// which can make the SystemVerilog output hard to read.
/// Calling this function on a value allows the name
/// of the corresponding SystemVerilog wire to be manually specified.
inline BanbaValue createNamedWire(BanbaValue value, StringRef name) {
  Value mlirValue = value;
  assert(mlirValue.getDefiningOp() && "cannot name a block argument");

  return circt::hw::WireOp::create(BanbaSugarScope::getBuilder(),
                                   BanbaSugarScope::getLoc(), mlirValue, name)
      .getResult();
}

/// `select(sel, trueValue, falseValue)` creates a multiplexer,
/// as a CIRCT comb.mux operation.
/// `sel` is 1 bit:
/// the result is `trueValue` when `sel` is 1, and `falseValue` when `sel` is 0.
inline BanbaValue select(BanbaValue sel, BanbaValue trueValue,
                         BanbaValue falseValue) {
  return circt::comb::MuxOp::create(BanbaSugarScope::getBuilder(),
                                    BanbaSugarScope::getLoc(), sel, trueValue,
                                    falseValue)
      .getResult();
}

/// `zext(value, bitwidth)` extends an integer to `bitwidth` bits,
/// by adding zeros above the most significant bit of `value`,
/// as a CIRCT comb.concat operation.
/// `bitwidth` must not be smaller than the bitwidth of `value`.
/// When the two bitwidths are equal, the result is `value` itself.
inline BanbaValue zext(BanbaValue value, unsigned bitwidth) {
  Value inValue = value;
  unsigned inBitwidth = inValue.getType().getIntOrFloatBitWidth();
  assert(bitwidth >= inBitwidth && "zext target width smaller than input");

  if (bitwidth == inBitwidth)
    return value;

  BanbaValue zeros(0, bitwidth - inBitwidth);
  return circt::comb::ConcatOp::create(BanbaSugarScope::getBuilder(),
                                       BanbaSugarScope::getLoc(), zeros,
                                       inValue)
      .getResult();
}

/// `trunc(value, bitwidth)` keeps the lowest `bitwidth` bits of an integer,
/// as a CIRCT comb.extract operation.
/// `bitwidth` must not be larger than the bitwidth of `value`.
/// When the two bitwidths are equal, the result is `value` itself.
inline BanbaValue trunc(BanbaValue value, unsigned bitwidth) {
  Value inValue = value;
  unsigned inBitwidth = inValue.getType().getIntOrFloatBitWidth();
  assert(bitwidth <= inBitwidth && "trunc target width larger than input");

  if (bitwidth == inBitwidth)
    return value;

  return circt::comb::ExtractOp::create(BanbaSugarScope::getBuilder(),
                                        BanbaSugarScope::getLoc(), inValue, 0,
                                        bitwidth)
      .getResult();
}

/// `extract(value, lowBit, bitwidth)` reads `bitwidth` bits of an integer,
/// starting at bit `lowBit`, as a CIRCT comb.extract operation.
/// e.g. `extract(value, 4, 2)` is bits 5 and 4 of `value`
inline BanbaValue extract(BanbaValue value, unsigned lowBit,
                          unsigned bitwidth) {
  return circt::comb::ExtractOp::create(BanbaSugarScope::getBuilder(),
                                        BanbaSugarScope::getLoc(), value,
                                        lowBit, bitwidth)
      .getResult();
}

/// `concatToInt(parts)` joins integers into one integer,
/// as a CIRCT comb.concat operation.
/// `parts[0]` becomes the least significant bits of the integer.
/// e.g. with 1-bit parts, `parts[i]` becomes bit i
/// With a single part, the result is the part itself.
inline BanbaValue concatToInt(ArrayRef<Value> parts) {
  if (parts.size() == 1)
    return parts[0];

  SmallVector<Value> mostSignificantFirst(parts.rbegin(), parts.rend());

  return circt::comb::ConcatOp::create(BanbaSugarScope::getBuilder(),
                                       BanbaSugarScope::getLoc(),
                                       mostSignificantFirst)
      .getResult();
}

/// `concatToArray(elements)` joins values of one type into an array,
/// as a CIRCT hw.array_create operation.
/// `elements[0]` becomes element 0 of the array.
inline BanbaValue concatToArray(ArrayRef<Value> elements) {
  SmallVector<Value> highestIndexFirst(elements.rbegin(), elements.rend());

  return circt::hw::ArrayCreateOp::create(BanbaSugarScope::getBuilder(),
                                          BanbaSugarScope::getLoc(),
                                          highestIndexFirst)
      .getResult();
}

/// Slices 'numElements' elements out of 'array',
/// starting at element 'lowIndex',
/// as a CIRCT hw.array_slice operation.
inline BanbaValue slice(BanbaValue array, unsigned lowIndex,
                        unsigned numElements) {
  Value mlirArray = array;
  auto arrayType = llvm::cast<circt::hw::ArrayType>(mlirArray.getType());

  unsigned indexWidth = llvm::Log2_32_Ceil(arrayType.getNumElements());
  BanbaValue lowIndexConstant(lowIndex, indexWidth);

  Type sliceType =
      circt::hw::ArrayType::get(arrayType.getElementType(), numElements);

  return circt::hw::ArraySliceOp::create(BanbaSugarScope::getBuilder(),
                                         BanbaSugarScope::getLoc(),
                                         sliceType,        // type of the slice
                                         mlirArray,        // input
                                         lowIndexConstant) // lowIndex
      .getResult();
}

/// Concatenates arrays into one array,
/// as a CIRCT hw.array_concat operation.
/// 'arrays[0]' becomes the lowest elements of the array.
inline BanbaValue concatArrays(ArrayRef<Value> arrays) {
  SmallVector<Value> highestFirst(arrays.rbegin(), arrays.rend());

  return circt::hw::ArrayConcatOp::create(BanbaSugarScope::getBuilder(),
                                          BanbaSugarScope::getLoc(),
                                          highestFirst)
      .getResult();
}

/// `arrayConstant(values, bitwidth)` creates an array of constants,
/// each of `bitwidth` bits.
/// `values[0]` becomes element 0 of the array.
/// e.g. `arrayConstant({1, 1, 0, 0}, 3)` is a ROM of four 3-bit numbers
inline BanbaValue arrayConstant(ArrayRef<int32_t> values, unsigned bitwidth) {
  SmallVector<Value> elements;
  for (int32_t value : values)
    elements.push_back(BanbaValue(value, bitwidth));

  return concatToArray(elements);
}

/// `castTo(value, type)` gives the bits of `value` the type `type`,
/// as a CIRCT hw.bitcast operation.
/// `type` must have as many bits as `value`.
/// When `value` already has `type`, the result is `value` itself.
/// e.g. an integer of 12 bits is cast to an array of four 3-bit elements
inline BanbaValue castTo(BanbaValue value, Type type) {
  Value mlirValue = value;
  if (mlirValue.getType() == type)
    return value;

  return circt::hw::BitcastOp::create(BanbaSugarScope::getBuilder(),
                                      BanbaSugarScope::getLoc(), type,
                                      mlirValue)
      .getResult();
}

/// `castToInt(value)` casts `value` to an integer
/// with as many bits as `value`.
inline BanbaValue castToInt(BanbaValue value) {
  Value mlirValue = value;
  unsigned bitwidth = circt::hw::getBitWidth(mlirValue.getType());

  return castTo(value, BanbaSugarScope::getBuilder().getIntegerType(bitwidth));
}

/// `zeroValue(type)` creates a value of `type` with each bit 0:
/// a constant integer 0 with as many bits as `type`, cast to `type`.
inline BanbaValue zeroValue(Type type) {
  unsigned bitwidth = circt::hw::getBitWidth(type);

  return castTo(BanbaValue(0, bitwidth), type);
}

/// `comment(lines)` creates a comment
/// inside the SystemVerilog module of the unit,
/// as a CIRCT sv.verbatim operation.
/// Each line of the comment gets "// " at the start.
/// The comment is printed above the logic that is created after the call.
inline void comment(ArrayRef<StringRef> lines) {
  std::string text;
  for (StringRef line : lines) {
    if (!text.empty())
      text += "\n";

    text += "// ";
    text += line;
  }

  circt::sv::VerbatimOp::create(BanbaSugarScope::getBuilder(),
                                BanbaSugarScope::getLoc(), text);
}

/// `comment(line)` creates a comment of one line.
inline void comment(StringRef line) { comment(ArrayRef<StringRef>(line)); }

/// Banba uses createOp to create an operation in one short line,
/// instead of the boilerplate that MLIR needs to create an operation.
/// createOp is for an operation that is defined with CallerParamUnit:
/// the inputs of the operation must exist when the operation is created.
/// The arguments of createOp are the inputs of the operation,
/// followed by the attributes of the operation.
/// e.g. `BanbaSugar::createOp<WrapSubOp>(a, b, modulo)`
template <typename OpT, typename... Args>
OpT createOp(Args &&...args) {
  OpT op = OpT::create(BanbaSugarScope::getBuilder(), BanbaSugarScope::getLoc(),
                       std::forward<Args>(args)...);
  op.constructRegion();
  return op;
}

/// Banba uses createOpFromConfig to create an operation in one short line,
/// instead of the boilerplate that MLIR needs to create an operation.
/// The types of the operation must be known from the configs alone,
/// so that the function can create a placeholder of the correct type
/// for each input, and pass the placeholders as the inputs of the operation.
/// This allows an operation to be created even before its inputs exist.
/// The named drivers of the operation later set each input to a real value.
template <typename OpT>
OpT createOpFromConfig() {
  mlir::OpBuilder &builder = BanbaSugarScope::getBuilder();
  mlir::Location loc = BanbaSugarScope::getLoc();
  ArchConfigAttr archConfig = BanbaSugarScope::getArchConfig();
  KernelConfigAttr kernelConfig = BanbaSugarScope::getKernelConfig();

  SmallVector<Value> placeholders;
  for (Type type : OpT::getExpectedOperandTypes(archConfig, kernelConfig))
    placeholders.push_back(
        PlaceholderOp::create(builder, loc, type).getValue());

  SmallVector<Type> resultTypes =
      OpT::getExpectedResultTypes(archConfig, kernelConfig);

  OpT op = OpT::create(builder, loc, resultTypes, placeholders);

  op.constructRegion();
  return op;
}

} // namespace BanbaSugar

/// Banba uses a BanbaReg object for a register.
/// The input of a register can depend on the output of the register,
/// e.g. the next value of a pointer is worked out from the pointer.
/// So a register is created before its input exists,
/// in the same way as a unit that is created with createOpFromConfig:
/// - `BanbaSugar::createReg` creates the register,
///   with a placeholder as the input of the register.
/// - `getValue` is the output of the register.
/// - `driveNext` later sets the input of the register to a real value.
///   The real value gets a named wire, `<name>_next`.
class BanbaReg {
public:
  BanbaReg(circt::seq::CompRegOp reg, StringRef name) : reg(reg), name(name) {}

  BanbaValue getValue() { return reg.getData(); }

  void driveNext(Value next) {
    driveOperand(reg.getOperation(), 0,
                 BanbaSugar::createNamedWire(next, name + "_next"));
  }

private:
  circt::seq::CompRegOp reg;

  /// The name of the register in the SystemVerilog.
  std::string name;
};

namespace BanbaSugar {

/// `createReg(clk, rst, resetValue, name)` creates a register,
/// as a CIRCT seq.compreg operation.
/// - The register takes its next value at each rising edge of `clk`.
/// - When `rst` is 1 at a rising edge of `clk`,
///   the register takes `resetValue` instead.
/// - The register has the type of `resetValue`.
/// - `name` is the name of the register in the SystemVerilog.
/// - The input of the register is a placeholder,
///   until `driveNext` sets the next value of the register.
inline BanbaReg createReg(Value clk, Value rst, BanbaValue resetValue,
                          StringRef name) {
  mlir::OpBuilder &builder = BanbaSugarScope::getBuilder();
  mlir::Location loc = BanbaSugarScope::getLoc();

  Value mlirResetValue = resetValue;
  Value placeholder =
      PlaceholderOp::create(builder, loc, mlirResetValue.getType()).getValue();

  return BanbaReg(circt::seq::CompRegOp::create(builder, loc,
                                                placeholder,    // input
                                                clk,            // clk
                                                rst,            // reset
                                                mlirResetValue, // resetValue
                                                name),          // name
                  name);
}

} // namespace BanbaSugar

} // namespace banba

#endif // BANBA_SUGAR_H
