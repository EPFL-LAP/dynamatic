`timescale 1ns/1ps
// divf with the Vivado floating-point IP cores, in the precision of the
// operands (tools/backend/vivado-ip has the scripts that create them), behind
// input registers, as in the VHDL backend: a latency of 1 cycle in the input
// registers and the IP core's (`lat_` in its name).
module divf #(
  parameter DATA_TYPE = 32
)(
  // inputs
  input  clk,
  input  rst,
  input  [DATA_TYPE - 1 : 0] lhs,
  input  lhs_valid,
  input  [DATA_TYPE - 1 : 0] rhs,
  input  rhs_valid,
  input  result_ready,
  // outputs
  output [DATA_TYPE - 1 : 0] result,
  output result_valid,
  output lhs_ready,
  output rhs_ready
);

  // Latency of the unit, as in the timing file.
  localparam LATENCY = DATA_TYPE == 64 ? 58 : 29;

  wire join_valid, oehb_ready, buff_valid;
  reg [DATA_TYPE - 1 : 0] lhs_r, rhs_r;

  // Instantiate the join node
  join_type #(
    .SIZE(2)
  ) join_inputs (
    .ins_valid  ({rhs_valid, lhs_valid}),
    .outs_ready (oehb_ready             ),
    .ins_ready  ({rhs_ready, lhs_ready}  ),
    .outs_valid (join_valid             )
  );

  always @(posedge clk) begin
    if (oehb_ready) begin
      lhs_r <= lhs;
      rhs_r <= rhs;
    end
  end

  generate
    if (DATA_TYPE == 64) begin : double_precision
      divf_vitis_hls_double_precision_lat_57 core_u (
        .aclk                 ( clk ),
        .aclken               ( oehb_ready ),
        .s_axis_a_tvalid      ( 1'b1 ),
        .s_axis_a_tdata       ( lhs_r ),
        .s_axis_b_tvalid      ( 1'b1 ),
        .s_axis_b_tdata       ( rhs_r ),
        .m_axis_result_tvalid ( ),
        .m_axis_result_tdata  ( result )
      );
    end else begin : single_precision
      divf_vitis_hls_single_precision_lat_28 core_u (
        .aclk                 ( clk ),
        .aclken               ( oehb_ready ),
        .s_axis_a_tvalid      ( 1'b1 ),
        .s_axis_a_tdata       ( lhs_r ),
        .s_axis_b_tvalid      ( 1'b1 ),
        .s_axis_b_tdata       ( rhs_r ),
        .m_axis_result_tvalid ( ),
        .m_axis_result_tdata  ( result )
      );
    end
  endgenerate

  // delay_buffer has the latency minus 1 cycle, and the OEHB the remaining one.
  delay_buffer #(
    .SIZE(LATENCY - 1)
  ) buff (
    .clk       ( clk ),
    .rst       ( rst ),
    .valid_in  ( join_valid ),
    .ready_in  ( oehb_ready ),
    .valid_out ( buff_valid )
  );

  oehb_dataless oehb_inst (
    .clk        ( clk ),
    .rst        ( rst ),
    .ins_valid  ( buff_valid ),
    .ins_ready  ( oehb_ready ),
    .outs_valid ( result_valid ),
    .outs_ready ( result_ready )
  );

endmodule
