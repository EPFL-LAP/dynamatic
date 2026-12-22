#include "LowerToHw.h"
#include "BanbaDialect.h"
#include "circt/Dialect/HW/HWAttributes.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/PortImplementation.h"
#include "circt/Dialect/SV/SVOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace banba;

/// Makes the ports of the hw.module of a Banba operation:
/// an input port for each input of the operation,
/// and an output port for each output of the operation.
///
/// - 'op' is the Banba operation.
///   'op' must have the PortNames interface.
static circt::hw::ModulePortInfo makePortInfo(Operation *op) {
  MLIRContext *context = op->getContext();

  // The names of the inputs and outputs of 'op'.
  auto portNames = cast<PortNames>(op);
  SmallVector<std::string> operandNames = portNames.getOperandNames();
  SmallVector<std::string> resultNames = portNames.getResultNames();

  SmallVector<circt::hw::PortInfo> ports;

  // An input port for each input of 'op'.
  // - The name of the port is the name of the input with "_i" at the end.
  // - "clk" and "rst" get no "_i".
  for (auto [index, type] : llvm::enumerate(op->getOperandTypes())) {
    std::string name = operandNames[index];
    if (name != "clk" && name != "rst")
      name += "_i";

    circt::hw::PortInfo port;
    port.name = mlir::StringAttr::get(context, name);
    port.type = type;
    port.dir = circt::hw::ModulePort::Direction::Input;
    port.argNum = index;
    ports.push_back(port);
  }

  // An output port for each output of 'op'.
  // - The name of the port is the name of the output with "_o" at the end.
  for (auto [index, type] : llvm::enumerate(op->getResultTypes())) {
    std::string name = resultNames[index] + "_o";

    circt::hw::PortInfo port;
    port.name = mlir::StringAttr::get(context, name);
    port.type = type;
    port.dir = circt::hw::ModulePort::Direction::Output;
    port.argNum = index;
    ports.push_back(port);
  }

  return circt::hw::ModulePortInfo(ports);
}

/// Makes the name of the hw.module of a Banba operation.
///
/// - 'op' is the Banba operation.
/// - 'lsqName' is the name of the LSQ.
/// - The name of the hw.module is 'lsqName', then the name of 'op'
///   with "_" in place of each ".".
///   e.g. banba.lsq with 'lsqName' "lsq1" becomes "lsq1_lsq"
/// - "shared." or "per_port." at the start of the name of the operation
///   is left out: an LSQ has only one of the two.
/// - With 'lsqName' at the start,
///   the modules of two LSQs in one circuit have different names.
/// - 'counts' holds how many times each name was made.
///   The first operation of a kind gets the name as it is,
///   and each later one gets "_1", "_2", ... at the end.
static std::string nameHWModule(Operation *op, StringRef lsqName,
                                llvm::StringMap<unsigned> &counts) {
  // 'stripDialect' removes "banba." from the name of the operation.
  StringRef mnemonic = op->getName().stripDialect();
  mnemonic.consume_front("shared.");
  mnemonic.consume_front("per_port.");

  std::string baseName = mnemonic.str();
  std::replace(baseName.begin(), baseName.end(), '.', '_');
  baseName = (lsqName + "_" + baseName).str();

  // - 'counts[baseName]' starts at 0 for a name that is not in 'counts'.
  // - With ++ after, 'index' is the count before we add one.
  unsigned index = counts[baseName]++;
  if (index == 0)
    return baseName;

  return baseName + "_" + std::to_string(index);
}

/// Stores the name of a SystemVerilog file on an operation,
/// so that CIRCT exports the operation to the SystemVerilog file.
///
/// - 'op' is the operation, e.g. a hw.module.
/// - 'outputFile' is the name of the SystemVerilog file.
/// - The name is stored as the attribute "output_file" of 'op'.
static void setOutputFileInHW(Operation *op, StringRef outputFile) {
  // We use 'getFromFilename' to make an 'OutputFileAttr' from 'outputFile'.
  // 'OutputFileAttr' is the type of attribute that CIRCT's export reads.
  auto fileAttr =
      circt::hw::OutputFileAttr::getFromFilename(op->getContext(), outputFile);

  // CIRCT's export looks for the attribute under the name "output_file".
  op->setAttr("output_file", fileAttr);
}

/// Creates a hw.module from a Banba operation,
/// and moves the operations inside the Banba operation into the hw.module.
///
/// - 'op' is the Banba operation.
///   No operation is inside 'op' after this function.
/// - 'modOp' is the module that the hw.module is created in.
/// - 'moduleName' is the name of the hw.module.
/// - 'outputFile' is the name of the SystemVerilog file
///   that CIRCT exports the hw.module to.
/// - The hw.module has an input port for each input of 'op',
///   and an output port for each output of 'op'.
/// - If 'op' has a module comment,
///   the module comment is printed above the hw.module.
///
/// Returns the hw.module.
static circt::hw::HWModuleOp createHWModule(OpBuilder &builder, ModuleOp modOp,
                                            ConstructsRegion op,
                                            StringRef moduleName,
                                            StringRef outputFile) {
  Block *banbaBody = op.getBodyBlock();
  Location loc = op->getLoc();

  // - 'guard' remembers where 'builder' creates operations now.
  // - At the end of this function, 'guard' puts 'builder' back there.
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(modOp.getBody());

  // We print the module comment of 'op' above the hw.module of 'op'.
  // - We use sv.verbatim: CIRCT exports the text of a sv.verbatim unchanged.
  // - Each line of the module comment gets "// " at the start.
  //   An empty line becomes "//".
  // - The sv.verbatim gets 'outputFile',
  //   so that CIRCT exports the sv.verbatim
  //   into the same SystemVerilog file as the hw.module.
  // - We do not use the attribute "comment" of hw.module:
  //   CIRCT fails on an empty line in the attribute "comment".
  if (std::optional<SmallVector<StringRef>> commentLines = getModComment(op)) {
    std::string comment;
    for (StringRef line : *commentLines) {
      if (!comment.empty())
        comment += "\n";

      comment += "//";
      if (!line.empty())
        comment += (" " + line).str();
    }

    auto commentOp = circt::sv::VerbatimOp::create(builder, loc, comment);
    setOutputFileInHW(commentOp, outputFile);
  }

  // A hw.module with a port for each input and output of 'op'.
  circt::hw::HWModuleOp hwMod = circt::hw::HWModuleOp::create(
      builder, loc, builder.getStringAttr(moduleName), makePortInfo(op));
  Block *hwModuleBody = hwMod.getBodyBlock();

  setOutputFileInHW(hwMod, outputFile);

  // - 'banbaOutput' is the banba.output that ends the block of 'op'.
  // - 'emptyHwOutput' is the hw.output
  //   that 'HWModuleOp::create' put in 'hwMod'.
  //   'emptyHwOutput' has no inputs.
  Operation *banbaOutput = banbaBody->getTerminator();
  Operation *emptyHwOutput = hwModuleBody->getTerminator();

  // We create a hw.output with the inputs of 'banbaOutput',
  // so the outputs of 'hwMod' are the outputs of 'op'.
  // The two old output operations are then not needed.
  builder.setInsertionPoint(emptyHwOutput);
  circt::hw::OutputOp hwOutput =
      circt::hw::OutputOp::create(builder, loc, banbaOutput->getOperands());
  emptyHwOutput->erase();
  banbaOutput->erase();

  // We move each operation of 'banbaBody' into 'hwModuleBody',
  // in front of 'hwOutput'.
  // - 'splice' moves the operations: 'banbaBody' is empty after it.
  hwModuleBody->getOperations().splice(hwOutput->getIterator(),
                                       banbaBody->getOperations());

  // We connect each operation in 'hwModuleBody' to the inputs of 'hwMod'.
  // - Each operation in 'hwModuleBody' came from the block of 'op'.
  // - An operation from the block of 'op' may use an input of 'op'.
  // - An input of 'op' is a value outside 'hwMod'.
  // - We change the operation to use the input of 'hwMod'
  //   at the same position as the input of 'op'.
  for (auto [index, opInput] : llvm::enumerate(op->getOperands())) {
    // 'opInput' is input number 'index' of 'op'.
    // 'moduleInput' is input number 'index' of 'hwMod'.
    mlir::BlockArgument moduleInput = hwModuleBody->getArgument(index);

    // 'opInput.getUses()' has one entry
    // for each place where an operation uses 'opInput'.
    // - With 'make_early_inc_range',
    //   we can change an entry while we loop over the entries.
    for (mlir::OpOperand &use : llvm::make_early_inc_range(opInput.getUses())) {
      // 'user' is the operation that uses 'opInput'.
      Operation *user = use.getOwner();

      // - If 'user' is in 'hwModuleBody', 'user' now uses 'moduleInput'.
      // - Otherwise 'user' is outside 'hwMod', and 'user' keeps 'opInput'.
      if (user->getBlock() == hwModuleBody)
        use.set(moduleInput);
    }
  }

  return hwMod;
}

/// Creates a hw.instance of 'hwMod' in place of 'op', and erases 'op'.
///
/// - 'op' is a Banba operation.
///   'op' must be inside another Banba operation.
/// - 'hwMod' is a hw.module with the same inputs and outputs as 'op'.
/// - 'moduleName' is the name of 'hwMod'.
/// - 'lsqName' is the name of the LSQ, which 'moduleName' starts with.
///
/// e.g. `%empty = banba.fifo(%clk) {}`
///      becomes `%empty = hw.instance "fifo" @lsq1_fifo(%clk)`
static void replaceWithInst(OpBuilder &builder, ConstructsRegion op,
                            circt::hw::HWModuleOp hwMod, StringRef moduleName,
                            StringRef lsqName) {
  Location loc = op->getLoc();

  // 'builder' creates operations in front of 'op'.
  builder.setInsertionPoint(op.getOperation());

  // 'instanceName' is 'moduleName' without 'lsqName' at the start.
  // e.g. with 'lsqName' "lsq1", "lsq1_fifo_1" becomes "fifo_1"
  StringRef instanceName = moduleName;
  instanceName.consume_front(lsqName);
  instanceName.consume_front("_");

  // Each input of 'op' is an input of 'instance'.
  SmallVector<Value> inputs(op->getOperands());
  circt::hw::InstanceOp instance =
      circt::hw::InstanceOp::create(builder, loc, hwMod, instanceName, inputs);

  // Each operation that uses an output of 'op'
  // now uses the output of 'instance' at the same position.
  // 'op' is then unused, so we erase 'op'.
  op->replaceAllUsesWith(instance.getResults());
  op->erase();
}

/// Erases the top-level operation and the banba.placeholder at each of its
/// inputs, so that only hw.module operations are left in the module.
///
/// - 'op' is the top-level operation:
///   the Banba operation that is not inside another Banba operation.
/// - 'createHWModule' must already have created a hw.module from 'op'.
/// - Each input of 'op' must be a banba.placeholder.
static void eraseTopLevelOp(ConstructsRegion op) {
  // The banba.placeholder at each input of 'op'.
  SmallVector<Operation *> placeholders;
  for (Value input : op->getOperands()) {
    Operation *placeholder = input.getDefiningOp();
    assert(placeholder && isa<PlaceholderOp>(placeholder) &&
           "each input of a top-level operation must be a banba.placeholder");
    placeholders.push_back(placeholder);
  }

  // We erase 'op' before each banba.placeholder:
  // MLIR does not allow us to erase an operation whose output is still used.
  op->erase();
  for (Operation *placeholder : placeholders)
    placeholder->erase();
}

/// Replaces each banba.placeholder in a hw.module with a zero of the same type,
/// so that CIRCT can export a hw.module that has outputs with no logic yet.
///
/// - 'hwMod' is the hw.module.
static void replacePlaceholdersWithZeros(OpBuilder &builder,
                                         circt::hw::HWModuleOp hwMod) {
  for (Operation &op : llvm::make_early_inc_range(*hwMod.getBodyBlock())) {
    auto placeholder = llvm::dyn_cast<PlaceholderOp>(&op);
    if (!placeholder)
      continue;

    Location loc = placeholder->getLoc();
    Type type = placeholder.getValue().getType();

    // 'builder' creates operations in front of 'placeholder'.
    builder.setInsertionPoint(placeholder);

    // A hw.constant is an integer.
    // 'zero' is an integer with as many bits as 'type'.
    int64_t width = circt::hw::getBitWidth(type);
    Value zero = circt::hw::ConstantOp::create(builder, loc, APInt(width, 0));

    // If 'type' is not an integer, e.g. a hw.array,
    // we use hw.bitcast to convert 'zero' to 'type'.
    if (zero.getType() != type)
      zero = circt::hw::BitcastOp::create(builder, loc, type, zero);

    // Each operation that uses 'placeholder' now uses 'zero'.
    // 'placeholder' is then unused, so we erase 'placeholder'.
    placeholder.getValue().replaceAllUsesWith(zero);
    placeholder->erase();
  }
}

/// Converts a Banba operation, and each Banba operation inside it,
/// into a hw.module.
///
/// - 'op' is the Banba operation.
/// - 'modOp' is the module that each hw.module is created in.
/// - 'lsqName' is the name of the LSQ.
///   The name of each hw.module starts with 'lsqName'.
/// - 'counts' holds how many times each hw.module name was made:
///   see 'nameHWModule'.
/// - 'sharedModules' holds the hw.module of each shared module key
///   that a Banba operation was already converted with.
/// - 'outputFile' is the SystemVerilog file that we lower 'op' into,
///   unless 'op' specifies a different SystemVerilog file
///   with "banba.output_file".
static void
handleOp(OpBuilder &builder, ModuleOp modOp, ConstructsRegion op,
         StringRef lsqName, llvm::StringMap<unsigned> &counts,
         llvm::DenseMap<SharedModuleKey, circt::hw::HWModuleOp> &sharedModules,
         StringRef outputFile) {
  std::optional<SharedModuleKey> key = getSharedModule(op);

  // If 'op' has a shared module key that already has a hw.module,
  // 'op' becomes a hw.instance of that hw.module.
  // No hw.module is created from 'op',
  // and the Banba operations inside 'op' are erased with 'op'.
  if (key && sharedModules.count(*key)) {
    circt::hw::HWModuleOp hwMod = sharedModules[*key];

    replaceWithInst(builder, op, hwMod, hwMod.getName(), lsqName);
  } else {
    // If 'op' specifies a different SystemVerilog file,
    // we lower 'op' into the SystemVerilog file of 'op'.
    // Each Banba operation inside 'op' then gets the SystemVerilog file of
    // 'op', unless the Banba operation inside 'op'
    // specifies a different SystemVerilog file.
    if (std::optional<StringRef> file = getOutputFile(op))
      outputFile = *file;

    // We convert each Banba operation inside 'op' before 'op'.
    // Each one is then a hw.instance inside 'op'
    // when we create the hw.module of 'op'.
    // - 'handleOp' erases the operation that 'handleOp' is called on.
    //   With 'make_early_inc_range',
    //   we can erase an operation while we loop over the operations.
    for (Operation &subOp : llvm::make_early_inc_range(*op.getBodyBlock()))
      if (auto subOpToLower = llvm::dyn_cast<ConstructsRegion>(&subOp))
        handleOp(builder, modOp, subOpToLower, lsqName, counts, sharedModules,
                 outputFile);

    std::string moduleName = nameHWModule(op.getOperation(), lsqName, counts);

    circt::hw::HWModuleOp hwMod =
        createHWModule(builder, modOp, op, moduleName, outputFile);

    replacePlaceholdersWithZeros(builder, hwMod);

    // 'op' is the first Banba operation with its shared module key.
    // Each later Banba operation with the key
    // becomes a hw.instance of 'hwMod'.
    if (key)
      sharedModules[*key] = hwMod;

    // 'op' is the top-level operation if 'op' is directly in 'modOp'.
    if (op->getParentOp() == modOp.getOperation())
      eraseTopLevelOp(op);
    else
      replaceWithInst(builder, op, hwMod, moduleName, lsqName);
  }
}

void banba::lowerToHw(ModuleOp modOp, StringRef lsqName) {
  OpBuilder builder(modOp.getContext());

  // 'baseOutputFile' is the SystemVerilog file of each Banba operation
  // that does not specify a SystemVerilog file.
  // e.g. with 'lsqName' "lsq1", "handshake_lsq1.sv"
  std::string baseOutputFile = ("handshake_" + lsqName + ".sv").str();

  llvm::StringMap<unsigned> counts;
  llvm::DenseMap<SharedModuleKey, circt::hw::HWModuleOp> sharedModules;

  for (Operation &op : llvm::make_early_inc_range(*modOp.getBody()))
    if (auto banbaOp = llvm::dyn_cast<ConstructsRegion>(&op))
      handleOp(builder, modOp, banbaOp, lsqName, counts, sharedModules,
               baseOutputFile);
}
