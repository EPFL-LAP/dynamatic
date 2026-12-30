from generators.support.unary import generate_unary


def generate_fptosi(name, params):
    """
    Generates fptosi (float32 to int32, rounding toward zero), as Vitis HLS
    2025.2 implements it (its library routine `generic_cast_IEEE754`, which
    it schedules in 3 stages at 4 ns): the exponent gives a shift, the shift
    scales the significand to the integer's magnitude, and the sign negates
    it. The registers are at the input and between the stages, so the latency
    is 3. Out-of-range inputs (NaN, infinities, magnitudes of 2^31 or more),
    for which C leaves the result undefined, give an unspecified result.
    """
    latency = params["latency"]
    if latency != 3:
        raise ValueError(f"fptosi has a latency of 3 cycles, got {latency}")

    signals = f"""
  -- Input register.
  signal ins_r : std_logic_vector(32 - 1 downto 0);
  -- Stage 1: the exponent minus its bias (127), in 9 bits, whose sign bit
  -- tells whether the magnitude is below 1 (a right shift); the shift
  -- amount, 127 - exponent for a right shift, exponent - 127 otherwise.
  signal unbiased_exp : unsigned(9 - 1 downto 0);
  signal right_shift_amount : unsigned(8 - 1 downto 0);
  signal is_right_shift, sign_1, is_right_shift_1 : std_logic;
  signal shift_amount, shift_amount_1 : unsigned(9 - 1 downto 0);
  -- The significand with its implicit 1, and a 0 below it, which scales it
  -- by 2^24.
  signal significand_1 : unsigned(25 - 1 downto 0);
  -- Stage 2: the significand shifted, of which the integer part (the bits
  -- 55 to 24) is the magnitude.
  signal shifted : unsigned(79 - 1 downto 0);
  signal sign_2 : std_logic;
  signal magnitude_2 : unsigned(32 - 1 downto 0);
    """

    body = f"""
  -- Stage 1. Adding 385 (2^9 - 127) subtracts the bias modulo 2^9.
  unbiased_exp <= resize(unsigned(ins_r(30 downto 23)), 9) + 385;
  is_right_shift <= unbiased_exp(8);
  right_shift_amount <= 127 - unsigned(ins_r(30 downto 23));
  shift_amount <= unsigned(resize(signed(right_shift_amount), 9)) when is_right_shift = '1' else unbiased_exp;

  -- Stage 2.
  shifted <= shift_right(resize(significand_1, 79), to_integer(shift_amount_1)) when is_right_shift_1 = '1'
             else shift_left(resize(significand_1, 79), to_integer(shift_amount_1));

  -- Stage 3.
  outs <= std_logic_vector(0 - magnitude_2) when sign_2 = '1' else std_logic_vector(magnitude_2);

  process (clk)
  begin
    if (clk'event and clk = '1') then
      if (valid_buffer_ready = '1') then
        ins_r <= ins;
        sign_1 <= ins_r(31);
        significand_1 <= unsigned('1' & ins_r(22 downto 0) & '0');
        is_right_shift_1 <= is_right_shift;
        shift_amount_1 <= shift_amount;
        sign_2 <= sign_1;
        magnitude_2 <= shifted(55 downto 24);
      end if;
    end if;
  end process;
    """

    return generate_unary(
        name=name,
        handshake_op="fptosi",
        bitwidth=32,
        signals=signals,
        body=body,
        extra_signals=params.get("extra_signals", None),
        latency=latency
    )
