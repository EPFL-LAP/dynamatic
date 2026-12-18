#include "mlir/TableGen/GenInfo.h"
#include "mlir/TableGen/Operator.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"

using namespace llvm;
using namespace mlir;
using mlir::tblgen::Operator;

/// Writes a named driver for each input of an operation.
///
/// - 'op' is the operation.
/// - 'os' is the generated file.
/// - A named driver is a function that sets one input to a value.
///   The name of the function is "drive", then the name of the input.
///   e.g. `driveClk(value)` sets the input "clk" to 'value'.
/// - An operation inherits the functions that each of its traits implements.
///   The trait 'HasNamedOperandDrivers' implements the named drivers,
///   so the operation inherits the named drivers.
///   e.g. `fifo.driveClk(clk)`
/// - Each operation has different inputs,
///   so we write a specialization of the trait for each operation.
///
/// e.g. the specialization for banba.lsq, where input number 0 is "clk":
///
///   template <>
///   class HasNamedOperandDrivers<::banba::LsqOp>
///       : public TraitBase<::banba::LsqOp, HasNamedOperandDrivers> {
///   public:
///     void driveClk(Value value) {
///       driveOperand(this->getOperation(), 0, value);
///     }
///   };
static void genOperandDrivers(const Operator &op, raw_ostream &os) {
  // 'opClass' is the C++ name of 'op' with its namespace,
  // e.g. "::banba::LsqOp".
  std::string opClass = op.getQualCppClassName();

  // The start of the specialization of the trait for 'opClass'.
  // - `template <>` is how C++ marks a specialization.
  // - 'TraitBase' is MLIR's base class for a trait.
  os << "template <>\n";
  os << "class HasNamedOperandDrivers<" << opClass << ">\n";
  os << "    : public TraitBase<" << opClass << ", HasNamedOperandDrivers> {\n";
  os << "public:\n";

  for (int index = 0; index < op.getNumOperands(); ++index) {
    // 'name' is the name of the input in CamelCase.
    // e.g. "ld_port_addr" becomes "LdPortAddr"
    std::string name =
        convertToCamelFromSnakeCase(op.getOperand(index).name, true);

    // The named driver of the input.
    // 'index' is written into the named driver as a number.
    os << "  void drive" << name << "(Value value) {\n";
    os << "    driveOperand(this->getOperation(), " << index << ", value);\n";
    os << "  }\n";
  }

  // The end of the specialization.
  os << "};\n\n";
}

/// Writes a named driver for each output of an operation.
///
/// - 'op' is the operation.
/// - 'os' is the generated file.
/// - A named driver is a function that sets one output to a value.
///   The name of the function is "drive", then the name of the output.
///   e.g. `driveEmpty(value)` sets the output "empty" to 'value'.
/// - An operation inherits the functions that each of its traits implements.
///   The trait 'HasNamedResultDrivers' implements the named drivers,
///   so the operation inherits the named drivers.
/// - Each operation has different outputs,
///   so we write a specialization of the trait for each operation.
///
/// e.g. the specialization for banba.lsq,
///      where output number 0 is "group_init_ready":
///
///   template <>
///   class HasNamedResultDrivers<::banba::LsqOp>
///       : public TraitBase<::banba::LsqOp, HasNamedResultDrivers> {
///   public:
///     void driveGroupInitReady(Value value) {
///       driveResult(this->getOperation(), 0, value);
///     }
///   };
static void genResultDrivers(const Operator &op, raw_ostream &os) {
  // 'opClass' is the C++ name of 'op' with its namespace,
  // e.g. "::banba::LsqOp".
  std::string opClass = op.getQualCppClassName();

  // The start of the specialization of the trait for 'opClass'.
  // - `template <>` is how C++ marks a specialization.
  // - 'TraitBase' is MLIR's base class for a trait.
  os << "template <>\n";
  os << "class HasNamedResultDrivers<" << opClass << ">\n";
  os << "    : public TraitBase<" << opClass << ", HasNamedResultDrivers> {\n";
  os << "public:\n";

  for (int index = 0; index < op.getNumResults(); ++index) {
    // 'name' is the name of the output in CamelCase.
    // e.g. "group_init_ready" becomes "GroupInitReady"
    std::string name =
        convertToCamelFromSnakeCase(op.getResultName(index), true);

    // The named driver of the output.
    // 'index' is written into the named driver as a number.
    os << "  void drive" << name << "(Value value) {\n";
    os << "    driveResult(this->getOperation(), " << index << ", value);\n";
    os << "  }\n";
  }

  // The end of the specialization.
  os << "};\n\n";
}

/// Writes a forward declaration of an operation.
///
/// - 'op' is the operation.
/// - 'os' is the generated file.
/// - The specialization of a trait for an operation names the operation,
///   and the operation is only defined after its traits.
///   With the forward declaration, C++ accepts the name of the operation.
///
/// e.g. for banba.lsq:
///
///   namespace banba { class LsqOp; }
static void genForwardDeclaration(const Operator &op, raw_ostream &os) {
  // 'opNamespace' is the C++ namespace of 'op', without the "::" at the start.
  // e.g. "::banba" becomes "banba"
  StringRef opNamespace = op.getCppNamespace();
  opNamespace.consume_front("::");

  StringRef opClass = op.getCppClassName();
  os << "namespace " << opNamespace << " { class " << opClass << "; }\n\n";
}

/// Writes the named drivers of each operation
/// that has the trait 'HasNamedOperandDrivers' or 'HasNamedResultDrivers'.
///
/// - 'records' holds each record that banba-tblgen read from the .td files.
/// - 'os' is the .inc file that we write the C++ code to.
///
/// Returns false, which is how a generator says that there was no error.
static bool genNamedDrivers(const RecordKeeper &records, raw_ostream &os) {
  // Each operation in a .td file is a record that derives from 'Op'.
  for (const Record *def : records.getAllDerivedDefinitions("Op")) {
    Operator op(*def);

    bool hasOperandDrivers =
        op.getTrait("::banba::OpTrait::HasNamedOperandDrivers");
    bool hasResultDrivers =
        op.getTrait("::banba::OpTrait::HasNamedResultDrivers");

    // We skip an operation that has neither trait.
    if (!hasOperandDrivers && !hasResultDrivers)
      continue;

    // A named driver holds the number of its input as a fixed number.
    // With a variadic input, the number of each later input is not fixed,
    // so we stop with an error.
    if (hasOperandDrivers && op.getNumVariableLengthOperands() > 0)
      PrintFatalError(def->getLoc(),
                      "named operand drivers need non-variadic operands");

    // The same for a variadic output.
    if (hasResultDrivers && op.getNumVariableLengthResults() > 0)
      PrintFatalError(def->getLoc(),
                      "named result drivers need non-variadic results");

    genForwardDeclaration(op, os);

    // Each specialization goes in the namespace of the traits of Banba.
    os << "namespace banba::OpTrait {\n\n";
    if (hasOperandDrivers)
      genOperandDrivers(op, os);
    if (hasResultDrivers)
      genResultDrivers(op, os);
    os << "} // namespace banba::OpTrait\n\n";
  }

  return false;
}

// With -gen-banba-named-drivers on the command line,
// banba-tblgen runs 'genNamedDrivers'.
static GenRegistration
    registration("gen-banba-named-drivers",
                 "Generate the named drivers of Banba's operations",
                 genNamedDrivers);
