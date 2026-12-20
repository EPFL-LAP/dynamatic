#include "mlir/TableGen/GenInfo.h"
#include "mlir/TableGen/Operator.h"
#include "llvm/TableGen/Record.h"

using namespace llvm;
using namespace mlir;
using mlir::tblgen::Operator;

// A generator of banba-tblgen.
//
// - banba-tblgen reads the .td files into records.
//   Each 'def' in a .td file becomes one record.
// - A generator is a function that writes C++ code.
//   The C++ code becomes a .inc file, which a C++ file includes.

/// Writes the definition of getOperandNames for the operation 'op'.
/// e.g. for banba.lsq:
///
///   ::llvm::SmallVector<std::string>
///   banba::LsqOp::getOperandNames() {
///     ::llvm::SmallVector<std::string> names;
///     names.push_back("clk");
///     names.push_back("rst");
///     return names;
///   }
static void genOperandNames(const Operator &op, raw_ostream &os) {
  // 'getQualCppClassName' returns the class of the operation
  // with the namespace of the class: "::banba::LsqOp".
  // - We remove the "::" at the start.
  //   C++ would read that "::" as a part of the return type on the line above.
  std::string qualClass = op.getQualCppClassName();
  StringRef opClass = StringRef(qualClass).ltrim(':');

  // The start of the definition.
  os << "::llvm::SmallVector<std::string>\n";
  os << opClass << "::getOperandNames() {\n";
  os << "  ::llvm::SmallVector<std::string> names;\n";

  // One push_back for each input of the operation,
  // with the name of the input from 'arguments' in the .td file.
  for (int index = 0; index < op.getNumOperands(); ++index) {
    StringRef name = op.getOperand(index).name;

    // An input that is a list holds a number of values
    // that is only known once the operation exists.
    // - We write a loop that adds one name for each value in the list.
    // - Each name is the name of the input, then "_",
    //   then the position of the value in the list.
    //   e.g. "inputs_0", "inputs_1"
    // - With one value in the list, the name is the name of the input.
    // - MLIR generates 'getODSOperandIndexAndLength' for each operation.
    //   '.second' is the number of values in the list.
    if (op.getOperand(index).isVariableLength()) {
      os << "  for (unsigned k = 0, n = getODSOperandIndexAndLength(" << index
         << ").second; k < n; ++k)\n";
      os << "    names.push_back(n == 1 ? std::string(\"" << name << "\") : \""
         << name << "_\" + std::to_string(k));\n";
    } else {
      os << "  names.push_back(\"" << name << "\");\n";
    }
  }

  // The end of the definition.
  os << "  return names;\n";
  os << "}\n\n";
}

/// Writes the definition of getResultNames for the operation 'op'.
/// e.g. for banba.lsq:
///
///   ::llvm::SmallVector<std::string>
///   banba::LsqOp::getResultNames() {
///     ::llvm::SmallVector<std::string> names;
///     names.push_back("group_init_ready");
///     names.push_back("ld_port_addr_ready");
///     return names;
///   }
static void genResultNames(const Operator &op, raw_ostream &os) {
  // The class of the operation, without the "::" at the start.
  std::string qualClass = op.getQualCppClassName();
  StringRef opClass = StringRef(qualClass).ltrim(':');

  // The start of the definition.
  os << "::llvm::SmallVector<std::string>\n";
  os << opClass << "::getResultNames() {\n";
  os << "  ::llvm::SmallVector<std::string> names;\n";

  // One push_back for each output of the operation,
  // with the name of the output from 'results' in the .td file.
  for (int index = 0; index < op.getNumResults(); ++index) {
    StringRef name = op.getResultName(index);
    os << "  names.push_back(\"" << name << "\");\n";
  }

  // The end of the definition.
  os << "  return names;\n";
  os << "}\n\n";
}

/// Writes the port names of each operation
/// that has the PortNames interface.
///
/// - 'records' holds each record that banba-tblgen read from the .td files.
/// - 'os' is the .inc file that we write the C++ code to.
///
/// Returns false, which is how a generator says that there was no error.
static bool genPortNames(const RecordKeeper &records, raw_ostream &os) {
  // Each operation in a .td file is a record that derives from 'Op'.
  for (const Record *def : records.getAllDerivedDefinitions("Op")) {
    // We wrap the record in an 'Operator',
    // so that we can ask for the traits and the inputs of the operation.
    Operator op(*def);

    // We skip an operation that does not have the PortNames interface.
    // - An operation lists an interface under the name <interface>::Trait.
    if (!op.getTrait("::banba::PortNames::Trait"))
      continue;

    genOperandNames(op, os);
    genResultNames(op, os);
  }

  return false;
}

// - 'GenRegistration' adds the generator to banba-tblgen.
// - With -gen-banba-port-names on the command line,
//   banba-tblgen runs 'genPortNames'.
// - The second string is the description that --help shows.
static GenRegistration
    registration("gen-banba-port-names",
                 "Generate the port names of Banba's operations", genPortNames);
