`timescale 1ns/1ps
// uitofp with the Vivado floating-point IP core uitofp_vitis_hls_single_precision_lat_5;
// tools/backend/vivado-ip has the script that creates it.
module uitofp #(
  parameter DATA_TYPE = 32
)(
  input  clk,
  input  rst,
  // input channel
  input  [DATA_TYPE - 1 : 0] ins,
  input  ins_valid,
  output ins_ready,
  // output channel
  output [32 - 1 : 0] outs,
  output outs_valid,
  input  outs_ready
);

  wire oehb_ready, ip_valid;
  wire [32 - 1 : 0] ip_ins;
  wire [32 - 1 : 0] ip_outs;

  // The IP core takes 32-bit integers; a narrower input (uitofp takes
  // integers of any width up to 32 bits) is zero-extended.
  assign ip_ins = ins;
  assign ins_ready = oehb_ready;

  // The IP core's pipeline (5 cycles) stalls with the output buffer, and the
  // output buffer adds 1 cycle to the latency.
  uitofp_vitis_hls_single_precision_lat_5 core_u (
    .aclk                 ( clk ),
    .aclken               ( oehb_ready ),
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
