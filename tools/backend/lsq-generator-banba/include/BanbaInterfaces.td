#ifndef BANBA_INTERFACES_TD
#define BANBA_INTERFACES_TD

include "mlir/IR/OpBase.td"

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

#endif // BANBA_INTERFACES_TD
