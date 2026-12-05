from generators.support.unary import generate_unary


def generate_bitreverse(name, params):
    bitwidth = params["bitwidth"]

    body = f"""
  reverse : for i in 0 to {bitwidth} - 1 generate
    outs(i) <= ins({bitwidth} - 1 - i);
  end generate;
    """

    return generate_unary(
        name=name,
        handshake_op="bitreverse",
        bitwidth=bitwidth,
        body=body,
        extra_signals=params.get("extra_signals", None),
    )
