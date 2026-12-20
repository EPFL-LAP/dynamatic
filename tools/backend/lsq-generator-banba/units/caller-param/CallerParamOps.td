#ifndef BANBA_CALLER_PARAM_OPS_TD
#define BANBA_CALLER_PARAM_OPS_TD

def Banba_WrapSubOp : CallerParamUnit<"wrap_sub", [SameOperandsAndResultType]> {
  let arguments = (ins
      Int:$a,
      Int:$b,
      I32Attr:$modulo);
  let results = (outs
      Int:$difference);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "WrapSub:",
        "the cyclic subtraction of two pointers of a queue.",
        "difference is a - b modulo the number of entries of the queue."};
  }];

  // The verifier checks 'modulo' and the bitwidth of 'a'.
  let hasVerifier = 1;
}

def Banba_OrReduceOp : CallerParamUnit<"or_reduce", [SameOperandsAndResultType]> {
  let arguments = (ins
      Variadic<AnyTypeOf<[Int, ArrayInt]>>:$inputs);
  let results = (outs
      AnyTypeOf<[Int, ArrayInt]>:$reduced);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "OrReduce:",
        "the OR of a list of values, as a balanced binary tree.",
        "With arrays, the OR is of each element with the same index."};
  }];
}

def SelectedHasElementTypeOfInputs : TypesMatchWith<
    "selected has the element type of inputs", "inputs", "selected",
    "cast<circt::hw::ArrayType>($_self).getElementType()">;

def Banba_OneHotMuxOp
    : CallerParamUnit<"one_hot_mux", [SelectedHasElementTypeOfInputs]> {
  let arguments = (ins
      Int:$one_hot_sel,
      ArrayInt:$inputs);
  let results = (outs
      Int:$selected);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "OneHotMux:",
        "selects one element of an array with a one-hot select.",
        "Each element is masked with its bit of the select,",
        "then the masked elements are OR-reduced (OrReduce)."};
  }];

  // The verifier checks that 'one_hot_sel' has one bit
  // for each element of 'inputs'.
  let hasVerifier = 1;
}

#endif // BANBA_CALLER_PARAM_OPS_TD
