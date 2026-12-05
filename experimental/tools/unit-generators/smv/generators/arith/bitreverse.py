from generators.support.arith_utils import *
from generators.support.utils import *


def generate_bitreverse(name, params):
    latency = params[ATTR_LATENCY]
    data_type = SmvScalarType(params[ATTR_BITWIDTH])
    abstract_data = params[ATTR_ABSTRACT_DATA]

    if abstract_data:
        return generate_abstract_unary_op(name, latency, data_type)
    else:
        return _generate_bitreverse(name, latency, data_type)


def _generate_bitreverse(name, latency, data_type):
    if data_type.bitwidth == 1:
        reversed_ins = "ins"
    else:
        # The first operand of the concatenation is the most significant part
        # of the result.
        reversed_ins = " :: ".join(
            f"ins[{i}:{i}]" for i in range(data_type.bitwidth))

    return f"""
{generate_unanary_op_header(name)}
  DEFINE outs := {reversed_ins};

  {generate_unary_op_handshake_manager(f"{name}__handshake_manager", {ATTR_LATENCY: latency})}
"""
