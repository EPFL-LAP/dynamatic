#ifndef DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBATYPES_H
#define DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBATYPES_H

#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqTypes.h"
#include "mlir/IR/BuiltinTypes.h"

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

#endif // DYNAMATIC_TOOLS_BACKEND_LSQ_GENERATOR_BANBA_BANBATYPES_H
