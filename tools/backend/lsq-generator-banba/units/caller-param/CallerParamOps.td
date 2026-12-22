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

def Banba_WrapAddOp : CallerParamUnit<"wrap_add", [SameOperandsAndResultType]> {
  let arguments = (ins
      Int:$a,
      Int:$b,
      I32Attr:$modulo);
  let results = (outs
      Int:$sum);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "WrapAdd:",
        "the cyclic addition of a number of entries to a pointer of a queue.",
        "sum is a + b modulo the number of entries of the queue."};
  }];

  // The verifier checks 'modulo' and the bitwidth of 'a'.
  let hasVerifier = 1;
}

def Banba_WrapAddConstOp
    : CallerParamUnit<"wrap_add_const", [SameOperandsAndResultType]> {
  let arguments = (ins
      Int:$a,
      I32Attr:$constant,
      I32Attr:$modulo);
  let results = (outs
      Int:$sum);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "WrapAddConst:",
        "the cyclic addition of a constant to a pointer of a queue.",
        "sum is a + constant modulo the number of entries of the queue."};
  }];

  // The verifier checks 'modulo', 'constant' and the bitwidth of 'a'.
  let hasVerifier = 1;
}

def Banba_OrReduceOp : CallerParamUnit<"or_reduce"> {
  let arguments = (ins
      Variadic<AnyTypeOf<[Int, ArrayInt]>>:$inputs);
  let results = (outs
      AnyTypeOf<[Int, ArrayInt]>:$reduced);

  // The type of 'reduced' is worked out from 'inputs':
  // - With one integer, 'reduced' is 1 bit.
  // - With a list of inputs, 'reduced' has the type of one input.
  let builders = [
    OpBuilder<(ins "Value":$input), [{
      build($_builder, $_state, $_builder.getI1Type(), input);
    }]>,
    OpBuilder<(ins "ValueRange":$inputs), [{
      build($_builder, $_state, inputs.front().getType(), inputs);
    }]>
  ];

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "OrReduce:",
        "an OR as a balanced binary tree.",
        "- With one integer, the OR is of the bits of the integer.",
        "- With a list of values, the OR is of the values with each other.",
        "  With arrays, the OR is of each element with the same index."};
  }];

  // The verifier checks that a single input is an integer,
  // and that the inputs of a list have one type.
  let hasVerifier = 1;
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
      AnyTypeOf<[Int, ArrayInt]>:$selected);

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

def Banba_IntToOneHotOp : CallerParamUnit<"int_to_one_hot"> {
  let arguments = (ins
      Int:$index);
  let results = (outs
      Int:$one_hot);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "IntToOneHot:",
        "converts an index to a one-hot value.",
        "Bit i of one_hot is 1 when index is equal to i."};
  }];

  // The verifier checks the bitwidth of 'one_hot'
  // and the bitwidth of 'index'.
  let hasVerifier = 1;
}

def Banba_CyclicLeftShiftOp
    : CallerParamUnit<"cyclic_left_shift",
                      [AllTypesMatch<["data", "shifted"]>]> {
  let arguments = (ins
      AnyTypeOf<[Int, ArrayInt]>:$data,
      Int:$shift_amount);
  let results = (outs
      AnyTypeOf<[Int, ArrayInt]>:$shifted);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "CyclicLeftShift:",
        "rotates data to the left by shift_amount positions.",
        "A position is a bit of an integer, or an element of an array.",
        "Position i of data becomes position i + shift_amount of shifted,",
        "modulo the number of positions."};
  }];

  // The verifier checks the number of positions of 'data'
  // and the bitwidth of 'shift_amount'.
  let hasVerifier = 1;
}

def Banba_CyclicPriorityMaskingOp
    : CallerParamUnit<"cyclic_priority_masking", [SameOperandsAndResultType]> {
  let arguments = (ins
      Int:$input,
      Int:$head_one_hot);
  let results = (outs
      Int:$masked);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "CyclicPriorityMasking:",
        "finds the closest set bit of the input from the head pointer",
        "(closest being cyclic)"};
  }];
}

def Banba_FifoBreakROp
    : CallerParamUnit<"fifo_break_r", [AllTypesMatch<["ins", "outs"]>]> {
  let arguments = (ins
      ClockType:$clk,
      I1:$rst,
      Int:$ins,
      I1:$ins_valid,
      I1:$outs_ready,
      I32Attr:$depth);
  let results = (outs
      Int:$outs,
      I1:$outs_valid,
      I1:$ins_ready,
      I1:$empty);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "FifoBreakR:",
        "a FIFO that breaks the combinational path of ready,",
        "and does not break the paths of data and valid.",
        "ins_ready is 1 when the FIFO is not full.",
        "When the FIFO is empty, ins goes directly to outs,",
        "and ins is stored only if outs_ready is 0.",
        "empty is 1 when no token is stored in the FIFO."};
  }];

  // The verifier checks 'depth'.
  let hasVerifier = 1;
}

#endif // BANBA_CALLER_PARAM_OPS_TD
