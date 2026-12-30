`timescale 1ns/1ps
// truncf with the Vivado floating-point IP core truncf_vitis_hls_double_to_single_precision_lat_0
// (tools/backend/vivado-ip has the script that creates it), which is
// combinational: the handshake signals are forwarded.
module truncf #(
  parameter INPUT_TYPE  = 64,
  parameter OUTPUT_TYPE = 32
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

  truncf_vitis_hls_double_to_single_precision_lat_0 core_u (
    .s_axis_a_tvalid      ( 1'b1 ),
    .s_axis_a_tdata       ( ins ),
    .m_axis_result_tvalid ( ),
    .m_axis_result_tdata  ( outs )
  );

  assign outs_valid = ins_valid;
  assign ins_ready = outs_ready;

endmodule
