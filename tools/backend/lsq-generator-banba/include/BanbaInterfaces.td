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

#endif // BANBA_INTERFACES_TD
