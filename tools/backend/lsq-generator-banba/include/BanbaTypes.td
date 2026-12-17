#ifndef BANBA_TYPES_TD
#define BANBA_TYPES_TD

// Shorter names for the types of the operations' inputs and outputs.
// These only check the kind of type (an integer, an array);
// the exact widths and sizes are checked against the configs
def Int : TypeAlias<AnySignlessInteger>;
def ArrayInt : Type<CPred<"isa<circt::hw::ArrayType>($_self)">, "hw.array">;
def ArrayI1 : Type<
    CPred<"isa<circt::hw::ArrayType>($_self) && "
          "cast<circt::hw::ArrayType>($_self).getElementType().isInteger(1)">,
    "hw.array of i1">;
def ClockType : Type<CPred<"isa<circt::seq::ClockType>($_self)">, "seq.clock">;

#endif // BANBA_TYPES_TD
