#include "BanbaConfig.h"
#include "BanbaDialect.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

static llvm::cl::OptionCategory banbaCategory("lsq-generator-banba options");

static llvm::cl::opt<std::string>
    archOption("arch", llvm::cl::desc("The arch config of the LSQ"),
               llvm::cl::Required, llvm::cl::cat(banbaCategory));

static llvm::cl::opt<std::string>
    kernelOption("kernel", llvm::cl::desc("The kernel config of the LSQ"),
                 llvm::cl::Required, llvm::cl::cat(banbaCategory));

int main(int argc, char **argv) {
  // Only show this program's own options in --help
  llvm::cl::HideUnrelatedOptions(banbaCategory);
  llvm::cl::ParseCommandLineOptions(argc, argv);

  // Loading a CIRCT dialect makes this program depend on CIRCT's headers and
  // libraries, which checks that Dynamatic's build finds both
  mlir::MLIRContext context;
  context.loadDialect<circt::hw::HWDialect>();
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

  // Create the lsq operation, with the two configs as its attributes
  banba::LsqOp::create(builder, builder.getUnknownLoc(), archConfig,
                       kernelConfig);

  // Print the module
  module->print(llvm::outs());
  return 0;
}
