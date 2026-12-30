from generators.support.unary import generate_unary
from generators.support.arith_ip import generate_vivado_ip_conversion_wrapper
from generators.support.utils import VIVADO_IMPL


def generate_extf(name, params):
    # The Vivado implementation wraps a Vivado floating-point IP core; the
    # other implementations use the conversion below.
    if params.get("fpu_impl") == VIVADO_IMPL:
        return generate_vivado_ip_conversion_wrapper(
            name=name,
            handshake_op="extf",
            input_bitwidth=32,
            output_bitwidth=64,
            latency=params["latency"],
            extra_signals=params.get("extra_signals", None)
        )

    signals = f"""
  signal float_value : float32;
  signal float_extended : float64;
    """

    body = f"""
  float_value     <= to_float(ins);
  float_extended  <= to_float64(float_value);
  outs            <= to_std_logic_vector(float_extended);
    """

    return generate_unary(
        name=name,
        handshake_op="extf",
        input_bitwidth=32,
        output_bitwidth=64,
        signals=signals,
        body=body,
        extra_signals=params.get("extra_signals", None),
    )
