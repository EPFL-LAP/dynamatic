#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H

#include "BanbaConfig.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqTypes.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include <optional>

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

// The declaration of the dialect, generated from Banba.td
#include "BanbaDialect.h.inc"

namespace banba {
using banba_config::ArchConfigAttr;
using banba_config::KernelConfigAttr;
using llvm::SmallVector;
using mlir::Type;
using mlir::Value;
using mlir::OpTrait::TraitBase;
} // namespace banba

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

namespace banba {

/// Builds the types of the operations' inputs and outputs
class Types {
public:
  // `explicit` stops an MLIRContext *
  // from being converted into a Types
  // without the code asking for it
  explicit Types(mlir::MLIRContext *context) : context(context) {}

  /// CIRCT's clock type
  mlir::Type Clock() const { return circt::seq::ClockType::get(context); }

  /// An integer of the given width
  mlir::Type Int(unsigned width) const {
    return mlir::IntegerType::get(context, width);
  }

  /// A CIRCT hardware array holding `length` integers of the given width
  mlir::Type Array(unsigned length, unsigned width) const {
    return circt::hw::ArrayType::get(mlir::IntegerType::get(context, width),
                                     length);
  }

private:
  mlir::MLIRContext *context;
};

} // namespace banba

//===----------------------------------------------------------------------===//
// Interfaces
//===----------------------------------------------------------------------===//

// The declaration of the interfaces of the dialect, generated from Banba.td
#include "BanbaInterfaces.h.inc"

//===----------------------------------------------------------------------===//
// Attributes
//===----------------------------------------------------------------------===//

namespace banba {

/// Returns the SystemVerilog file
/// that the attribute "banba.output_file" of a Banba operation specifies.
///
/// - 'op' is the Banba operation.
/// - Without the attribute "banba.output_file" on 'op',
///   the result is std::nullopt.
std::optional<llvm::StringRef> getOutputFile(mlir::Operation *op);

} // namespace banba

//===----------------------------------------------------------------------===//
// Drivers
//===----------------------------------------------------------------------===//

namespace banba {

/// Sets an input of an operation to a value.
///
/// banba-tblgen generates a named driver for each input of an operation,
/// so that we specify an input by the name of the input,
/// and not by the number of the input.
/// Each named driver calls 'driveOperand' with the number of its input.
/// e.g. `fifo.driveClk(clk)` calls `driveOperand(fifo, 0, clk)`
///
/// - 'op' is the operation.
/// - 'index' is the number of the input.
/// - 'value' is the value.
void driveOperand(mlir::Operation *op, unsigned index, mlir::Value value);

/// Sets an output of an operation to a value.
///
/// banba-tblgen generates a named driver for each output of an operation,
/// so that we specify an output by the name of the output,
/// and not by the number of the output.
/// Each named driver calls 'driveResult' with the number of its output.
/// e.g. inside banba.fifo, `driveEmpty(empty)`
///      calls `driveResult(fifo, 0, empty)`
///
/// - 'op' is the operation.
/// - 'index' is the number of the output.
/// - 'value' is the value.
///   'value' must be inside 'op'.
void driveResult(mlir::Operation *op, unsigned index, mlir::Value value);

namespace OpTrait {

/// The primary template of the trait 'HasNamedOperandDrivers',
/// which has no named drivers.
///
/// - banba-tblgen writes a specialization of the trait for each operation,
///   with the named drivers of the operation.
/// - C++ needs the primary template to exist before a specialization.
template <typename ConcreteType>
class HasNamedOperandDrivers
    : public TraitBase<ConcreteType, HasNamedOperandDrivers> {};

/// The primary template of the trait 'HasNamedResultDrivers',
/// which has no named drivers.
template <typename ConcreteType>
class HasNamedResultDrivers
    : public TraitBase<ConcreteType, HasNamedResultDrivers> {};

} // namespace OpTrait
} // namespace banba

// The specializations of the two traits for each operation,
// generated by banba-tblgen.
#include "BanbaNamedDrivers.h.inc"

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

// The declaration of the operations of the dialect, generated from Banba.td
#define GET_OP_CLASSES
#include "Banba.h.inc"

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBADIALECT_H
