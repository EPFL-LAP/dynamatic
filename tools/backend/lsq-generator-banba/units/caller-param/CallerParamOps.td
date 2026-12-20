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

#endif // BANBA_CALLER_PARAM_OPS_TD
