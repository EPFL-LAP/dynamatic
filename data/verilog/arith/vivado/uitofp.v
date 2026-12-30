`timescale 1ns/1ps
// uitofp with the Vivado floating-point IP core uitofp_vitis_hls_single_precision_lat_5
// (tools/backend/vivado-ip has the script that creates it), behind an input
// register, as in the VHDL backend: a latency of 6 cycles, 1 in the input
// register and 5 in the IP core.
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
  output [31 : 0] outs,
  output outs_valid,
  input  outs_ready
);

  wire oehb_ready, buff_valid;
  reg [31 : 0] ins_r;

  // The register zero-extends a narrower input (uitofp takes integers of
  // any width up to 32 bits) to the 32 bits of the IP core.

  always @(posedge clk) begin
    if (oehb_ready)
      ins_r <= ins;
  end

  uitofp_vitis_hls_single_precision_lat_5 core_u (
    .aclk                 ( clk ),
    .aclken               ( oehb_ready ),
    .s_axis_a_tvalid      ( 1'b1 ),
    .s_axis_a_tdata       ( ins_r ),
    .m_axis_result_tvalid ( ),
    .m_axis_result_tdata  ( outs )
  );

  // delay_buffer has the latency minus 1 cycle, and the OEHB the remaining one.
  delay_buffer #(
    .SIZE(6 - 1)
  ) buff (
    .clk       ( clk ),
    .rst       ( rst ),
    .valid_in  ( ins_valid ),
    .ready_in  ( oehb_ready ),
    .valid_out ( buff_valid )
  );

  oehb_dataless oehb_inst (
    .clk        ( clk ),
    .rst        ( rst ),
    .ins_valid  ( buff_valid ),
    .ins_ready  ( oehb_ready ),
    .outs_valid ( outs_valid ),
    .outs_ready ( outs_ready )
  );

  assign ins_ready = oehb_ready;

endmodule
