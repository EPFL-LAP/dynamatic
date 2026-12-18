#ifndef BANBA_TRAITS_TD
#define BANBA_TRAITS_TD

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

#endif // BANBA_TRAITS_TD
