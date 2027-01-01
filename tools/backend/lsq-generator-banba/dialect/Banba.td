#ifndef BANBA_TD
#define BANBA_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "BanbaConfig.td"

def Banba_Dialect : Dialect {
  let name = "banba";
  let cppNamespace = "::banba";

  let summary = "Banba dialect for generating out-of-order spatial LSQs";
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

// Shorter names for the types of the operations' inputs and outputs.
// These only check the kind of type (an integer, an array);
// the exact widths and sizes are checked against the configs
def Int : TypeAlias<AnySignlessInteger>;
def ArrayInt : Type<CPred<"isa<circt::hw::ArrayType>($_self)">, "hw.array">;
def ClockType : Type<CPred<"isa<circt::seq::ClockType>($_self)">, "seq.clock">;

//===----------------------------------------------------------------------===//
// Traits
//===----------------------------------------------------------------------===//

// Tells MLIR that the order of the operations inside a region does not matter:
// as with wires in hardware,
// a value may be used above the operation that produces it
def GraphRegion : TraitList<[
    NativeOpTrait<"HasOnlyGraphRegion">,
    RegionKindInterface]>;

// With the trait 'HasNamedOperandDrivers',
// an operation inherits a named driver for each of its inputs.
// e.g. `fifo.driveClk(clk)`
// - banba-tblgen generates the named drivers of each operation.
// - With 'cppNamespace', we tell mlir-tblgen
//   that the C++ code of the trait is in the namespace "::banba::OpTrait".
//   mlir-tblgen otherwise looks for the trait in "::mlir::OpTrait",
//   where the traits of MLIR are.
def HasNamedOperandDrivers : NativeOpTrait<"HasNamedOperandDrivers"> {
  let cppNamespace = "::banba::OpTrait";
}

// With the trait 'HasNamedResultDrivers',
// an operation inherits a named driver for each of its outputs.
// e.g. `driveEmpty(empty)`
def HasNamedResultDrivers : NativeOpTrait<"HasNamedResultDrivers"> {
  let cppNamespace = "::banba::OpTrait";
}

//===----------------------------------------------------------------------===//
// Interfaces
//===----------------------------------------------------------------------===//

// mlir-tblgen generates the C++ code of an interface
// only when the interface is defined in the file that mlir-tblgen is run on.
// We run mlir-tblgen on Banba.td, so the interfaces are defined here.

// Lets an operation state the exact type
// that each of its inputs and outputs must have for the given configs.
// The types are checked against it when the IR is verified
def ExpectedTypes : OpInterface<"ExpectedTypes"> {
  let cppNamespace = "::banba";
  let methods = [
    StaticInterfaceMethod<
        "The types that the operation's inputs must have, in order.",
        "SmallVector<Type>", "getExpectedOperandTypes",
        (ins "ArchConfigAttr":$archConfig,
             "KernelConfigAttr":$kernelConfig)>,
    StaticInterfaceMethod<
        "The types that the operation's outputs must have, in order.",
        "SmallVector<Type>", "getExpectedResultTypes",
        (ins "ArchConfigAttr":$archConfig,
             "KernelConfigAttr":$kernelConfig)>,
  ];
}

// Banba operations correspond to sub-modules
// each operation is responsible for adding its own internal sub-operations
// and wiring them together
// as well as possibly adding some direct RTL logic
// (or purely RTL logic if an operation has no sub-modules)
//
// This interface declares that an operation contains code to handle
// building its level of the hierarchy
//
// We call the constructRegion function on an operation to have that
// code run
def ConstructsRegion : OpInterface<"ConstructsRegion"> {
  let cppNamespace = "::banba";
  let methods = [
    InterfaceMethod<"Populate this operation's internal region "
                    "with its nested region ops, any comb/seq implementation, "
                    "and wire them together correctly.",
                    "void", "constructRegion">,
    InterfaceMethod<"The single block of the op's region.",
                    "::mlir::Block *", "getBodyBlock", (ins),
                    /*methodBody=*/[{ return &$_op->getRegion(0).front(); }]>,
  ];
}

// Lets an operation give the name of each of its inputs and outputs,
// which become the names of the ports of its hw.module
def PortNames : OpInterface<"PortNames"> {
  let cppNamespace = "::banba";
  let methods = [
    InterfaceMethod<
        "The name of each of the operation's inputs, in order.",
        "SmallVector<std::string>", "getOperandNames">,
    InterfaceMethod<
        "The name of each of the operation's outputs, in order.",
        "SmallVector<std::string>", "getResultNames">,
  ];
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

// Banba uses ConfigParamUnit to define a unit in tablegen
// without repeated boilerplate.
//
// The unit derives the type of each input and each output
// from the two configs.
// The unit does this by implementing the ExpectedTypes interface,
// which has two functions:
// getExpectedOperandTypes and getExpectedResultTypes.
//
// ConfigParamUnit adds to the unit:
// - ExpectedTypes: the declaration of those two functions.
// - GraphRegion: the operations inside the unit can be in any order.
// - HasNamedOperandDrivers and HasNamedResultDrivers:
//   a named driver for each input and each output.
// - PortNames: the name of each input and each output.
// - ConstructsRegion: constructRegion, which builds the inside of the unit.
// - One region, which holds the inside of the unit.
class ConfigParamUnit<string mnemonic, list<Trait> traits = []>
    : Op<Banba_Dialect, mnemonic,
    [ExpectedTypes, GraphRegion, HasNamedOperandDrivers, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>] # traits> {
  let regions = (region SizedRegion<1>:$body);
}

// Banba uses CallerParamUnit to define a unit in tablegen
// without repeated boilerplate.
//
// The unit gets the type of each input and each output
// from the code that creates the unit, and not from the configs.
// This allows a small unit to be used in several places
// with different bitwidths.
// e.g. the cyclic subtraction is used once for each queue.
//
// The inputs are passed when the unit is created.
// The unit therefore has no placeholders for the inputs,
// and no named drivers for the inputs.
//
// The unit still has a placeholder for each output.
// The placeholders for the outputs are created after the unit is created,
// so the type of each placeholder is read from the unit itself.
//
// CallerParamUnit adds to the unit:
// - GraphRegion: the operations inside the unit can be in any order.
// - HasNamedResultDrivers: a named driver for each output.
// - PortNames: the name of each input and each output.
// - ConstructsRegion: constructRegion, which builds the inside of the unit.
// - One region, which holds the inside of the unit.
class CallerParamUnit<string mnemonic, list<Trait> traits = []>
    : Op<Banba_Dialect, mnemonic,
    [GraphRegion, HasNamedResultDrivers,
     DeclareOpInterfaceMethods<PortNames>,
     DeclareOpInterfaceMethods<ConstructsRegion>] # traits> {
  let regions = (region SizedRegion<1>:$body);
}

include "CommonOps.td"
include "../units/caller-param/CallerParamOps.td"
include "../units/lsq/LsqOp.td"
include "../units/group-allocator/GroupAllocatorOps.td"
include "../units/load-queue/LoadQueueOps.td"
include "../units/store-queue/StoreQueueOps.td"
include "../units/order-matrix/OrderMatrixOps.td"
include "../units/port-to-queue-dispatcher/PortToQueueDispatcherOps.td"
include "../units/dependency-check/DependencyCheckOps.td"
include "../units/write-response/WriteResponseOps.td"
include "../units/load-issue/LoadIssueOps.td"
include "../units/load-return/LoadReturnOps.td"
include "../units/get-load-info/GetLoadInfoOps.td"
include "../units/load-addr-ready/LoadAddrReadyOps.td"
include "../units/get-store-info/GetStoreInfoOps.td"
include "../units/older-load-check/OlderLoadCheckOps.td"
include "../units/store-issue/StoreIssueOps.td"
include "../units/store-data-ready/StoreDataReadyOps.td"
include "../units/memory-control-fsm/MemoryControlFsmOps.td"
include "../units/memory-handshake/MemoryHandshakeOps.td"

#endif // BANBA_TD
