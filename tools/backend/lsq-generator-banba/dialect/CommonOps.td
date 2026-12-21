#ifndef BANBA_COMMON_OPS_TD
#define BANBA_COMMON_OPS_TD

// Ends the inside of a component,
// and carries the values of the component's outputs
def Banba_OutputOp : Op<Banba_Dialect, "output", [Terminator]> {
  let summary = "Carries a component's output port values";
  let arguments = (ins Variadic<AnyType>:$outputs);
  let assemblyFormat = "($outputs^ `:` type($outputs))? attr-dict";
}

// Stands in for a value that does not exist yet,
// and is replaced once the real value exists
def Banba_PlaceholderOp : Op<Banba_Dialect, "placeholder"> {
  let results = (outs AnyType:$value);
  let assemblyFormat = "attr-dict `:` type($value)";

  let extraClassDeclaration = [{
    /// Sets each input that reads the placeholder to 'value',
    /// and deletes the placeholder.
    ///
    /// - 'value' must have the type of the placeholder.
    void replaceWith(Value value) {
      getValue().replaceAllUsesWith(value);
      erase();
    }
  }];
}

#endif // BANBA_COMMON_OPS_TD
