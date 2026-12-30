`timescale 1ns/1ps
// extf with the Vivado floating-point IP core extf_vitis_hls_single_to_double_precision_lat_0
// (tools/backend/vivado-ip has the script that creates it), which is
// combinational: the handshake signals are forwarded.
module extf #(
  parameter INPUT_TYPE  = 32,
  parameter OUTPUT_TYPE = 64
)(
  input  clk,
  input  rst,
  // input channel
  input  [INPUT_TYPE - 1 : 0] ins,
  input  ins_valid,
  output ins_ready,
  // output channel
  output [OUTPUT_TYPE - 1 : 0] outs,
  output outs_valid,
  input  outs_ready
);

  extf_vitis_hls_single_to_double_precision_lat_0 core_u (
    .s_axis_a_tvalid      ( 1'b1 ),
    .s_axis_a_tdata       ( ins ),
    .m_axis_result_tvalid ( ),
    .m_axis_result_tdata  ( outs )
  );

  assign outs_valid = ins_valid;
  assign ins_ready = outs_ready;

endmodule
