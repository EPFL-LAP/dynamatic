`timescale 1ns/1ps
// truncf with the Vivado floating-point IP core truncf_vitis_hls_double_to_single_precision_lat_0;
// tools/backend/vivado-ip has the script that creates it.
module truncf #(
  parameter INPUT_TYPE = 64,
  parameter OUTPUT_TYPE = 32
)(
  input  clk,
  input  rst,
  // input channel
  input  [INPUT_TYPE - 1 : 0] ins,
  input  ins_valid,
  output ins_ready,
  // output channel
  output [32 - 1 : 0] outs,
  output outs_valid,
  input  outs_ready
);

  wire oehb_ready, ip_valid;
  wire [64 - 1 : 0] ip_ins;
  wire [32 - 1 : 0] ip_outs;

  assign ip_ins = ins;
  assign ins_ready = oehb_ready;

  // The IP core is combinational, so the output buffer alone makes the
  // latency (1 cycle).
  truncf_vitis_hls_double_to_single_precision_lat_0 core_u (
    .s_axis_a_tvalid      ( ins_valid ),
    .s_axis_a_tdata       ( ip_ins ),
    .m_axis_result_tvalid ( ip_valid ),
    .m_axis_result_tdata  ( ip_outs )
  );

  oehb #(
    .DATA_TYPE(32)
  ) oehb_U (
    .clk        ( clk ),
    .rst        ( rst ),
    .ins        ( ip_outs ),
    .ins_valid  ( ip_valid ),
    .ins_ready  ( oehb_ready ),
    .outs       ( outs ),
    .outs_valid ( outs_valid ),
    .outs_ready ( outs_ready )
  );

endmodule
