#include "BanbaConfig.h"
#include "BanbaDialect.h"
#include "BanbaOps.h"
#include "LowerToHw.h"
#include "circt/Conversion/ExportVerilog.h"
#include "circt/Conversion/SeqToSV.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

static llvm::cl::OptionCategory banbaCategory("lsq-generator-banba options");

static llvm::cl::opt<std::string>
    archOption("arch", llvm::cl::desc("The arch config of the LSQ"),
               llvm::cl::Required, llvm::cl::cat(banbaCategory));

static llvm::cl::opt<std::string>
    kernelOption("kernel", llvm::cl::desc("The kernel config of the LSQ"),
                 llvm::cl::Required, llvm::cl::cat(banbaCategory));

static llvm::cl::opt<std::string> svDir(
    "sv-dir",
    llvm::cl::desc("Directory to write the generated SystemVerilog files to"),
    llvm::cl::Required, llvm::cl::cat(banbaCategory));

int main(int argc, char **argv) {
  // Only show this program's own options in --help
  llvm::cl::HideUnrelatedOptions(banbaCategory);
  llvm::cl::ParseCommandLineOptions(argc, argv);

  // Loading a CIRCT dialect makes this program depend on CIRCT's headers and
  // libraries, which checks that Dynamatic's build finds both
  mlir::MLIRContext context;
  context.loadDialect<circt::hw::HWDialect>();
  context.loadDialect<circt::seq::SeqDialect>();
  context.loadDialect<circt::sv::SVDialect>();
  context.loadDialect<banba_config::BanbaConfigDialect>();
  context.loadDialect<banba::BanbaDialect>();

  // Parse the two configs of the LSQ
  // Exit with an error if either is not the expected attribute
  auto archConfig = llvm::dyn_cast_if_present<banba_config::ArchConfigAttr>(
      mlir::parseAttribute(archOption, &context));
  auto kernelConfig = llvm::dyn_cast_if_present<banba_config::KernelConfigAttr>(
      mlir::parseAttribute(kernelOption, &context));
  if (!archConfig) {
    llvm::errs() << "Cannot parse --arch as an arch config\n";
    return 1;
  }
  if (!kernelConfig) {
    llvm::errs() << "Cannot parse --kernel as a kernel config\n";
    return 1;
  }

  // Create an empty module
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));

  // Make a builder which creates operations inside the module
  mlir::OpBuilder builder(&context);
  builder.setInsertionPointToEnd(module->getBody());

  mlir::Location loc = builder.getUnknownLoc();

  // A placeholder of the expected type for each input of the LSQ
  llvm::SmallVector<mlir::Value> placeholders;
  for (mlir::Type type :
       banba::LsqOp::getExpectedOperandTypes(archConfig, kernelConfig))
    placeholders.push_back(
        banba::PlaceholderOp::create(builder, loc, type).getValue());

  banba::LsqOp::Properties properties;
  properties.arch = archConfig;
  properties.kernel = kernelConfig;

  // Create the lsq operation, with the two configs as its attributes
  banba::LsqOp lsqOp = banba::LsqOp::create(
      builder, loc,
      banba::LsqOp::getExpectedResultTypes(archConfig, kernelConfig),
      placeholders, properties);

  // - 'LsqOp::create' gives 'lsqOp' a region with no block.
  // - We use 'emplaceBlock' to add the one block of the region.
  mlir::Block &body = lsqOp.getBody().emplaceBlock();

  // We point 'builder' at 'body',
  // so 'builder' now creates operations inside 'lsqOp'.
  builder.setInsertionPointToEnd(&body);

  // A placeholder of the expected type for each output of 'lsqOp'.
  llvm::SmallVector<mlir::Value> outputPlaceholders;
  for (mlir::Type type : lsqOp->getResultTypes())
    outputPlaceholders.push_back(
        banba::PlaceholderOp::create(builder, loc, type).getValue());

  // - The output operation ends 'body'.
  // - The inputs of the output operation are the values
  //   of the outputs of 'lsqOp'.
  banba::OutputOp::create(builder, loc, outputPlaceholders);

  // 'constructRegion' creates the operations inside 'lsqOp'.
  lsqOp.constructRegion();

  // 'lowerToHw' converts each Banba operation in 'module' into a hw.module.
  banba::lowerToHw(*module, kernelConfig.getName());

  // Print the module
  module->print(llvm::outs());

  // We run CIRCT's 'LowerSeqToSV' pass before the export,
  // so that the clock type becomes a 1-bit integer.
  // - MLIR only runs a pass through a pass manager.
  mlir::PassManager seqPassManager(&context);
  seqPassManager.addPass(circt::createLowerSeqToSVPass());

  if (mlir::failed(seqPassManager.run(module->getOperation()))) {
    llvm::errs() << "seq-to-sv lowering failed\n";
    return 1;
  }

  // We use 'exportSplitVerilog' to write the SystemVerilog files into 'svDir'.
  // - Each hw.module goes to the SystemVerilog file
  //   that the attribute "output_file" of the hw.module specifies.
  if (mlir::failed(circt::exportSplitVerilog(*module, svDir))) {
    llvm::errs() << "SystemVerilog export failed\n";
    return 1;
  }

  return 0;
}
