//===- unit-characterization-gen.cpp - One-unit circuits for timing -------===//
//
// Dynamatic is under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Generates a Handshake function that instantiates a single unit, for the
/// characterization of the unit's delays (see
/// characterize.py, next to this file). Next to the function, it writes the
/// role of each of the function's data ports (data, condition), so that the
/// characterization knows which paths make up each delay class without
/// knowing the unit. The output directory is specific to the unit and
/// bitwidth: the files of a previous call are overwritten.
///
/// Example: `unit-characterization-gen handshake.mux 32 <dir>` writes
/// `<dir>/unit.mlir`:
///
///   module {
///     handshake.func @unit(%index: <i1>, %ins_0: <i32>, %ins_1: <i32>,
///                          %start: <>) -> (outs: <i32>, end: <>) {
///       %0 = mux %index [%ins_0, %ins_1] : <i1>, [<i32>, <i32>] to <i32>
///       end %0, %start : <i32>, <>
///     }
///   }
///
/// and `<dir>/ports.json`:
///
///   {
///     "inputs": [
///       {"name": "index", "role": "condition", "width": 1},
///       {"name": "ins_0", "role": "data", "width": 32},
///       {"name": "ins_1", "role": "data", "width": 32}
///     ],
///     "outputs": [
///       {"name": "outs", "role": "data", "width": 32}
///     ]
///   }
///
//===----------------------------------------------------------------------===//

#include "dynamatic/Dialect/Handshake/HandshakeDialect.h"
#include "dynamatic/Dialect/Handshake/HandshakeInterfaces.h"
#include "dynamatic/Dialect/Handshake/HandshakeOps.h"
#include "dynamatic/Dialect/Handshake/HandshakeTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <functional>
#include <optional>

using namespace llvm;
using namespace mlir;
using namespace dynamatic;

static cl::OptionCategory mainCategory("Application options");

static cl::opt<bool> listUnits("list",
                               cl::desc("Print the supported units and exit"),
                               cl::cat(mainCategory));

static cl::opt<std::string> unitName(cl::Positional,
                                     cl::desc("<unit, e.g., handshake.addi>"),
                                     cl::cat(mainCategory));

static cl::opt<unsigned> bitwidth(cl::Positional,
                                  cl::desc("<bitwidth of the data channels>"),
                                  cl::cat(mainCategory));

static cl::opt<std::string> outputDir(cl::Positional,
                                      cl::desc("<output directory>"),
                                      cl::cat(mainCategory));

static cl::opt<std::string>
    fpuImpl("fpu-impl", cl::init("flopoco"),
            cl::desc("Implementation of the floating-point units: flopoco or "
                     "vivado (the Vivado IP cores)"),
            cl::cat(mainCategory));

namespace {

/// Role of a data port of the one-unit function in the delay classes of the
/// timing file.
enum class PortRole {
  /// A data channel.
  Data,
  /// A data channel that steers tokens (e.g., the select of a mux).
  Condition,
};

/// The results of a unit built inside the one-unit function, and the role of
/// each.
struct BuiltUnit {
  SmallVector<Value> results;
  SmallVector<PortRole> resultRoles;
};

/// Builds a unit from the function's arguments `args`, in the order of the
/// entry's `inputRoles`; `dataType` is the type of the data channels.
using UnitBuilder = std::function<BuiltUnit(OpBuilder &builder, Location loc,
                                            ValueRange args, Type dataType)>;

/// An integer or float element type of a given bitwidth.
struct ElemTypeSpec {
  bool isFloat;
  unsigned bitwidth;
};

/// A unit that the tool can instantiate.
struct UnitEntry {
  StringRef name;
  SmallVector<PortRole> inputRoles;
  UnitBuilder build;
  /// Whether the unit is a floating-point unit, whose data channels are floats
  /// and which has several implementations (see `--fpu-impl`).
  bool isFloat = false;
  /// Whether the unit has several implementations (see `--fpu-impl`), which
  /// the key of its timing model includes: all floating-point units, and the
  /// conversions that implement FPUImplInterface.
  bool hasFPUImpl = false;
  /// The element types of the operand and the result of a conversion, which
  /// its verifier fixes (e.g., i32 and f32 for `sitofp`); the unit is
  /// generated only for the operand's bitwidth, which keys its timing model.
  std::optional<std::pair<ElemTypeSpec, ElemTypeSpec>> conversionTypes;
};

} // namespace

/// Returns the element type that `spec` describes.
static Type getElemType(OpBuilder &builder, ElemTypeSpec spec) {
  if (!spec.isFloat)
    return builder.getIntegerType(spec.bitwidth);
  return spec.bitwidth == 32 ? Type(builder.getF32Type())
                             : Type(builder.getF64Type());
}

/// A unit with two data operands and one data result, created with the
/// builder of `OpTy` that infers the result type.
template <typename OpTy>
static UnitEntry binaryUnit() {
  return {OpTy::getOperationName(),
          {PortRole::Data, PortRole::Data},
          [](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
            auto op = OpTy::create(builder, loc, args[0], args[1]);
            return BuiltUnit{{op->getResult(0)}, {PortRole::Data}};
          }};
}

/// A floating-point unit with two data operands and one data result, created
/// with the builder of `OpTy` that infers the result type.
template <typename OpTy>
static UnitEntry floatBinaryUnit() {
  UnitEntry entry = binaryUnit<OpTy>();
  entry.isFloat = true;
  entry.hasFPUImpl = true;
  return entry;
}

/// A conversion from an `operand` element type to a `result` one (e.g., from
/// i32 to f32 for `sitofp`), created with the builder of `OpTy`.
template <typename OpTy>
static UnitEntry conversionUnit(ElemTypeSpec operand, ElemTypeSpec result) {
  UnitEntry entry{
      OpTy::getOperationName(),
      {PortRole::Data},
      [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
        auto op = OpTy::create(
            builder, loc,
            handshake::ChannelType::get(getElemType(builder, result)), args[0]);
        return BuiltUnit{{op.getResult()}, {PortRole::Data}};
      }};
  entry.hasFPUImpl =
      OpTy::template hasTrait<handshake::FPUImplInterface::Trait>();
  entry.conversionTypes = {operand, result};
  return entry;
}

/// Returns the units that the tool can instantiate.
static SmallVector<UnitEntry> getUnits() {
  constexpr PortRole data = PortRole::Data, cond = PortRole::Condition;
  return {
      binaryUnit<handshake::AddIOp>(),
      binaryUnit<handshake::SubIOp>(),
      binaryUnit<handshake::AndIOp>(),
      binaryUnit<handshake::OrIOp>(),
      binaryUnit<handshake::XOrIOp>(),
      binaryUnit<handshake::ShLIOp>(),
      binaryUnit<handshake::ShRSIOp>(),
      binaryUnit<handshake::ShRUIOp>(),
      // Pipelined units, whose latency comes from the timing file.
      binaryUnit<handshake::MulIOp>(),
      binaryUnit<handshake::DivSIOp>(),
      binaryUnit<handshake::DivUIOp>(),
      binaryUnit<handshake::RemSIOp>(),
      binaryUnit<handshake::RemUIOp>(),
      floatBinaryUnit<handshake::AddFOp>(),
      floatBinaryUnit<handshake::SubFOp>(),
      floatBinaryUnit<handshake::MulFOp>(),
      floatBinaryUnit<handshake::DivFOp>(),
      // The conversions, between the only types that their verifiers accept
      // (uitofp also accepts narrower integers, which it zero-extends).
      conversionUnit<handshake::SIToFPOp>({/*isFloat=*/false, 32},
                                          {/*isFloat=*/true, 32}),
      conversionUnit<handshake::UIToFPOp>({/*isFloat=*/false, 32},
                                          {/*isFloat=*/true, 32}),
      conversionUnit<handshake::FPToSIOp>({/*isFloat=*/true, 32},
                                          {/*isFloat=*/false, 32}),
      conversionUnit<handshake::ExtFOp>({/*isFloat=*/true, 32},
                                        {/*isFloat=*/true, 64}),
      conversionUnit<handshake::TruncFOp>({/*isFloat=*/true, 64},
                                          {/*isFloat=*/true, 32}),
      {handshake::CmpFOp::getOperationName(),
       {data, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         auto op = handshake::CmpFOp::create(
             builder, loc, handshake::CmpFPredicate::OLT, args[0], args[1]);
         return BuiltUnit{{op.getResult()}, {data}};
       },
       /*isFloat=*/true},
      {handshake::CmpIOp::getOperationName(),
       {data, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         // The signed comparison uses the carry chain, unlike the equality,
         // so it is the slowest predicate.
         auto op = handshake::CmpIOp::create(
             builder, loc, handshake::CmpIPredicate::slt, args[0], args[1]);
         return BuiltUnit{{op.getResult()}, {data}};
       }},
      {handshake::MergeOp::getOperationName(),
       {data, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         auto op = handshake::MergeOp::create(builder, loc, dataType, args);
         return BuiltUnit{{op.getResult()}, {data}};
       }},
      {handshake::MuxOp::getOperationName(),
       {cond, data, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         auto op = handshake::MuxOp::create(builder, loc, dataType, args[0],
                                            args.drop_front());
         return BuiltUnit{{op.getResult()}, {data}};
       }},
      {handshake::ControlMergeOp::getOperationName(),
       {data, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         auto op = handshake::ControlMergeOp::create(
             builder, loc, dataType,
             handshake::ChannelType::get(builder.getIntegerType(1)), args);
         return BuiltUnit{{op.getResult(), op.getIndex()}, {data, cond}};
       }},
      {handshake::ConditionalBranchOp::getOperationName(),
       {cond, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         auto op = handshake::ConditionalBranchOp::create(builder, loc, args[0],
                                                          args[1]);
         return BuiltUnit{{op.getTrueResult(), op.getFalseResult()},
                          {data, data}};
       }},
      {handshake::SelectOp::getOperationName(),
       {cond, data, data},
       [=](OpBuilder &builder, Location loc, ValueRange args, Type dataType) {
         auto op = handshake::SelectOp::create(
             builder, loc, args[0], args[1], args[2],
             /*antitokenDepth=*/IntegerAttr());
         return BuiltUnit{{op.getResult()}, {data}};
       }},
  };
}

/// Returns `names` followed by `extra`, as an array attribute.
static ArrayAttr getPortNames(MLIRContext *ctx, ArrayRef<std::string> names,
                              StringRef extra) {
  SmallVector<Attribute> attrs;
  for (const std::string &name : names)
    attrs.push_back(StringAttr::get(ctx, name));
  attrs.push_back(StringAttr::get(ctx, extra));
  return ArrayAttr::get(ctx, attrs);
}

/// Returns the ports with names `names`, roles `roles`, and channel types
/// `types`, as JSON objects with their name, role, and data width.
static json::Array toJSON(ArrayRef<std::string> names, ArrayRef<PortRole> roles,
                          TypeRange types) {
  json::Array array;
  for (auto [name, role, type] : llvm::zip_equal(names, roles, types)) {
    array.push_back(json::Object{
        {"name", name},
        {"role", role == PortRole::Data ? "data" : "condition"},
        {"width", cast<handshake::ChannelType>(type).getDataBitWidth()}});
  }
  return array;
}

/// Writes `contents` to the file `name` of the output directory.
static LogicalResult
writeFile(StringRef name, llvm::function_ref<void(raw_ostream &)> contents) {
  std::string path = (outputDir + "/" + name).str();
  std::error_code error;
  raw_fd_ostream os(path, error);
  if (error) {
    errs() << "cannot open '" << path << "': " << error.message() << "\n";
    return failure();
  }
  contents(os);
  return success();
}

/// Returns the bitwidths that `unit` can be generated for: floating-point
/// units are single or double precision, and a conversion has the bitwidth of
/// its operand.
static SmallVector<unsigned> getBitwidths(const UnitEntry &unit) {
  if (unit.conversionTypes)
    return {unit.conversionTypes->first.bitwidth};
  if (!unit.isFloat)
    return {1, 2, 4, 8, 16, 32, 64};
  return {32, 64};
}

/// Returns the key of the timing model of `unit` in the timing file, which
/// includes the implementation of a unit that has several (e.g.,
/// `handshake.addf.vivado`), as in TimingDatabase::getModel.
static std::string getTimingModelKey(const UnitEntry &unit,
                                     handshake::FPUImpl impl) {
  if (!unit.hasFPUImpl)
    return unit.name.str();
  return (unit.name + "." + handshake::stringifyEnum(impl)).str();
}

int main(int argc, char **argv) {
  InitLLVM y(argc, argv);
  cl::HideUnrelatedOptions(mainCategory);
  cl::ParseCommandLineOptions(
      argc, argv,
      "Writes <output directory>/unit.mlir, a Handshake function that\n"
      "instantiates the unit alone, and <output directory>/ports.json, the\n"
      "role of each data port of the function. The data ports are named\n"
      "after the unit's; the function also has a start argument and an end\n"
      "result, which no delay class uses.\n");

  std::optional<handshake::FPUImpl> impl = handshake::symbolizeFPUImpl(fpuImpl);
  if (!impl) {
    errs() << "unknown floating-point implementation '" << fpuImpl << "'\n";
    return 1;
  }

  // Example of a line: `handshake.addf handshake.addf.vivado 32`
  SmallVector<UnitEntry> units = getUnits();
  if (listUnits) {
    for (const UnitEntry &unit : units) {
      outs() << unit.name << " " << getTimingModelKey(unit, *impl) << " "
             << llvm::join(llvm::map_range(
                               getBitwidths(unit),
                               [](unsigned w) { return std::to_string(w); }),
                           ",")
             << "\n";
    }
    return 0;
  }
  if (unitName.empty() || !bitwidth || outputDir.empty()) {
    errs() << "expected <unit> <bitwidth> <output directory>\n";
    return 1;
  }
  const UnitEntry *unit = llvm::find_if(
      units, [](const UnitEntry &entry) { return entry.name == unitName; });
  if (unit == units.end()) {
    errs() << "unsupported unit '" << unitName << "' (see --list)\n";
    return 1;
  }
  if (!llvm::is_contained(getBitwidths(*unit), bitwidth)) {
    errs() << "'" << unitName << "' does not support " << bitwidth
           << " bits with " << fpuImpl << " (see --list)\n";
    return 1;
  }

  MLIRContext ctx;
  ctx.loadDialect<handshake::HandshakeDialect>();
  OpBuilder builder(&ctx);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> modOp = ModuleOp::create(loc);
  builder.setInsertionPointToStart(modOp->getBody());

  // The function's type and port names are set once the unit has been built,
  // as they come from the unit.
  auto funcOp = handshake::FuncOp::create(builder, loc, "unit",
                                          builder.getFunctionType({}, {}));
  Block *body = new Block();
  funcOp.getBody().push_back(body);
  builder.setInsertionPointToStart(body);
  Type dataElemType = unit->isFloat
                          ? (bitwidth == 32 ? Type(builder.getF32Type())
                                            : Type(builder.getF64Type()))
                          : Type(builder.getIntegerType(bitwidth));
  Type dataType = handshake::ChannelType::get(dataElemType);
  Type condType = handshake::ChannelType::get(builder.getIntegerType(1));
  // The type of the data operands, which differs from that of the data
  // results for a conversion.
  Type operandType = unit->conversionTypes
                         ? handshake::ChannelType::get(getElemType(
                               builder, unit->conversionTypes->first))
                         : dataType;
  for (PortRole role : unit->inputRoles)
    body->addArgument(role == PortRole::Data ? operandType : condType, loc);
  BuiltUnit built = unit->build(builder, loc, body->getArguments(), dataType);

  Value start = body->addArgument(handshake::ControlType::get(&ctx), loc);
  SmallVector<Value> endOperands(built.results);
  endOperands.push_back(start);
  handshake::EndOp::create(builder, loc, endOperands);
  funcOp.setType(builder.getFunctionType(body->getArgumentTypes(),
                                         ValueRange(endOperands).getTypes()));

  // The function's ports are named after the unit's (e.g., `lhs`, `rhs`, and
  // `result` for a binary unit): the function's arguments are the unit's
  // operands, and the function's results the unit's results, in order.
  auto namedIO =
      cast<handshake::NamedIOInterface>(built.results.front().getDefiningOp());
  assert(namedIO->getOperands() == body->getArguments().drop_back() &&
         "the function's arguments must be the unit's operands, in order");
  SmallVector<std::string> inputNames, resultNames;
  for (unsigned idx = 0, e = unit->inputRoles.size(); idx < e; ++idx)
    inputNames.push_back(namedIO.getOperandName(idx));
  for (unsigned idx = 0, e = built.results.size(); idx < e; ++idx)
    resultNames.push_back(namedIO.getResultName(idx));
  funcOp->setAttr("argNames", getPortNames(&ctx, inputNames, "start"));
  funcOp->setAttr("resNames", getPortNames(&ctx, resultNames, "end"));

  // The latency (of a pipelined unit) and the internal delay are set later,
  // from the timing file, by the pass that sets them in the flow.
  if (auto fpuOp =
          dyn_cast<handshake::FPUImplInterface>(namedIO.getOperation()))
    fpuOp.setFPUImpl(*impl);

  if (failed(verify(*modOp)))
    return 1;

  if (std::error_code error = sys::fs::create_directories(outputDir)) {
    errs() << "cannot create '" << outputDir << "': " << error.message()
           << "\n";
    return 1;
  }
  if (failed(
          writeFile("unit.mlir", [&](raw_ostream &os) { modOp->print(os); })))
    return 1;
  json::Object ports{
      {"inputs", toJSON(inputNames, unit->inputRoles,
                        TypeRange(body->getArgumentTypes()).drop_back())},
      {"outputs", toJSON(resultNames, built.resultRoles,
                         ValueRange(built.results).getTypes())}};
  if (failed(writeFile("ports.json", [&](raw_ostream &os) {
        os << formatv("{0:2}", json::Value(std::move(ports))) << "\n";
      })))
    return 1;
  return 0;
}
