#ifndef BANBA_DIALECT_H
#define BANBA_DIALECT_H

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
#include "mlir/Interfaces/InferTypeOpInterface.h"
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
using llvm::ArrayRef;
using llvm::SmallVector;
using llvm::StringRef;
using mlir::DenseI32ArrayAttr;
using mlir::Operation;
using mlir::Type;
using mlir::Value;
using mlir::ValueRange;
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

/// Specifies the SystemVerilog file of a unit,
/// so that a large unit is printed into a file of its own.
/// This function can only be called while a BanbaSugarScope is active.
///
/// - 'op' is the unit.
/// - 'suffix' is the end of the name of the file.
///   e.g. with 'suffix' "group_allocator" in the LSQ "lsq1",
///        the file is "handshake_lsq1_group_allocator.sv"
/// - Each unit inside 'op' is printed into the file of 'op',
///   unless the unit inside 'op' specifies a file of its own.
/// - The file is stored as the attribute "banba.output_file" of 'op'.
void setOutputFile(mlir::Operation *op, llvm::StringRef suffix);

/// Stores a module comment on a unit.
///
/// A unit describes itself in a module comment.
/// The module comment is printed above the module of the unit
/// in the SystemVerilog,
/// so that the SystemVerilog can be read without the source of Banba.
///
/// The module comment of a unit is defined in the tablegen of the unit,
/// as the constant 'ModComment'.
/// The tablegen of a unit is the equivalent of a header file:
/// the tablegen holds what faces the outside of the unit,
/// which is the inputs, the outputs and the module comment.
///
/// - 'op' is the unit.
/// - 'lines' is the module comment, with one entry for each line.
///   An empty line is allowed.
/// - The module comment is stored
///   as the attribute "banba.mod_comment" of 'op'.
void setModComment(Operation *op, ArrayRef<StringRef> lines);

/// Stores a module comment of one line on a unit.
///
/// - 'op' is the unit.
/// - 'line' is the module comment.
void setModComment(Operation *op, StringRef line);

/// Returns the module comment
/// that the attribute "banba.mod_comment" of a unit specifies,
/// with one entry for each line.
///
/// - 'op' is the unit.
/// - Without the attribute "banba.mod_comment" on 'op',
///   the result is std::nullopt.
std::optional<SmallVector<StringRef>> getModComment(Operation *op);

/// Adds a line at the end of the module comment of a unit.
///
/// A unit uses this for a line that is built from a value,
/// so that the constant lines of the module comment stay in the tablegen.
/// e.g. banba.wrap_sub adds a line that names its modulo.
///
/// - 'op' is the unit.
///   'op' must already have a module comment.
/// - 'line' is the line.
void appendToModComment(Operation *op, StringRef line);

/// Units with the same shared module key are printed as one module:
/// the first unit with the key is printed as a module,
/// and each later unit with the key is only an instance of that module.
///
/// Banba does not deduplicate identical units automatically.
/// The key is set by hand, on units that are created in a loop
/// and are known to be identical.
/// e.g. an IntToOneHot unit for each entry of a queue
///
/// Banba does not validate that units with the same key are identical.
using SharedModuleKey = unsigned;

/// Returns a shared module key that no unit has yet.
///
/// e.g. called once above a loop that creates a unit for each entry,
///      so that each unit of the loop is given the same key.
SharedModuleKey newSharedModuleKey();

/// Stores a shared module key on a unit.
///
/// - 'op' is the unit.
/// - 'key' is the shared module key.
/// - The key is stored as the attribute "banba.shared_module" of 'op'.
void setSharedModule(Operation *op, SharedModuleKey key);

/// Returns the shared module key
/// that the attribute "banba.shared_module" of a unit specifies.
///
/// - 'op' is the unit.
/// - Without the attribute "banba.shared_module" on 'op',
///   the result is std::nullopt.
std::optional<SharedModuleKey> getSharedModule(Operation *op);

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

#endif // BANBA_DIALECT_H
