#ifndef BANBA_TRAITS_TD
#define BANBA_TRAITS_TD

// Tells MLIR that the order of the operations inside a region does not matter:
// as with wires in hardware,
// a value may be used above the operation that produces it
def GraphRegion : TraitList<[
    NativeOpTrait<"HasOnlyGraphRegion">,
    RegionKindInterface]>;

#endif // BANBA_TRAITS_TD
