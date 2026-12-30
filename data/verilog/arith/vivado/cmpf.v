`timescale 1ns/1ps


module ENTITY_NAME #(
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
  output result,
  output result_valid,
  output lhs_ready,
  output rhs_ready
);

  //assert(DATA_TYPE == 32) else $error("ENTITY_NAME currently only supports 32-bit floating point operands");

  wire constant_one = 1'b1;
  wire [ DATA_TYPE + 1 :0] ip_lhs, ip_rhs;
  wire [ 7 :0] ip_result;
  reg [7:0] opcode;
  wire join_valid, oehb_ready;

  reg [10*8 : 0] cmp_predicate = "COMPARATOR";

  // Instantiate the join node
  join_type #(
    .SIZE(2)
  ) join_inputs (
    .ins_valid  ({rhs_valid, lhs_valid}),
    .outs_ready (oehb_ready             ),
    .ins_ready  ({rhs_ready, lhs_ready}  ),
    .outs_valid (join_valid             )
  );

  // Operations of the Vivado IP core. The ordered comparisons are false when
  // an operand is NaN; "unordered" and "not equal" are true.
  localparam [7:0]
    AP_OEQ = 8'b00010100,
    AP_OGT = 8'b00100100,
    AP_OGE = 8'b00110100,
    AP_OLT = 8'b00001100,
    AP_OLE = 8'b00011100,
    AP_UNE = 8'b00101100,
    AP_UNO = 8'b00000100;

  // Whether the result of the core is complemented
  reg is_complemented;

  // Compare the two strings
  reg [10*8:0] oeq_type = "OEQ";
  reg [10*8:0] ogt_type = "OGT";
  reg [10*8:0] oge_type = "OGE";
  reg [10*8:0] olt_type = "OLT";
  reg [10*8:0] ole_type = "OLE";
  reg [10*8:0] ord_type = "ORD";
  reg [10*8:0] ugt_type = "UGT";
  reg [10*8:0] uge_type = "UGE";
  reg [10*8:0] ult_type = "ULT";
  reg [10*8:0] ule_type = "ULE";
  reg [10*8:0] une_type = "UNE";
  reg [10*8:0] uno_type = "UNO";

  // The 14 predicates are 7 pairs of complementary predicates: OLT/UGE,
  // OLE/UGT, OGT/ULE, OGE/ULT, OEQ/UNE, ORD/UNO, and ONE/UEQ. The 7 operations
  // of the core cover the pair OEQ/UNE twice and the pair ONE/UEQ not at all.
  // A predicate that the core does not have is the complement of the other
  // predicate of its pair, except ONE and UEQ: they need two results (e.g.,
  // ONE is UNE and not UNO), so a second core or a NaN check on the operands.
  always @(*) begin
    is_complemented = 1'b0;
    if(cmp_predicate == oeq_type) begin
      opcode = AP_OEQ;
    end
    else if (cmp_predicate == ogt_type) begin
      opcode = AP_OGT;
    end
    else if (cmp_predicate == oge_type) begin
      opcode = AP_OGE;
    end
    else if (cmp_predicate == olt_type) begin
      opcode = AP_OLT;
    end
    else if (cmp_predicate == ole_type) begin
      opcode = AP_OLE;
    end
    else if (cmp_predicate == ord_type) begin
      opcode = AP_UNO;
      is_complemented = 1'b1;
    end
    else if (cmp_predicate == ugt_type) begin
      opcode = AP_OLE;
      is_complemented = 1'b1;
    end
    else if (cmp_predicate == uge_type) begin
      opcode = AP_OLT;
      is_complemented = 1'b1;
    end
    else if (cmp_predicate == ult_type) begin
      opcode = AP_OGE;
      is_complemented = 1'b1;
    end
    else if (cmp_predicate == ule_type) begin
      opcode = AP_OGT;
      is_complemented = 1'b1;
    end
    else if (cmp_predicate == une_type) begin
      opcode = AP_UNE;
    end
    else if (cmp_predicate == uno_type) begin
      opcode = AP_UNO;
    end else begin
      $fatal("Unsupported comparator predicate"); 
    end
  end

  // The IP core is combinational, behind input registers as in the VHDL
  // backend: a latency of 1 cycle, which the OEHB propagates for the valid.
  reg [DATA_TYPE - 1 : 0] lhs_r, rhs_r;

  always @(posedge clk) begin
    if (oehb_ready) begin
      lhs_r <= lhs;
      rhs_r <= rhs;
    end
  end

  oehb_dataless oehb_inst (
    .clk        ( clk ),
    .rst        ( rst ),
    .ins_valid  ( join_valid ),
    .ins_ready  ( oehb_ready ),
    .outs_valid ( result_valid ),
    .outs_ready ( result_ready )
  );

  // The Vivado IP core, in the precision of the operands; tools/backend/vivado-ip
  // has the scripts that create them.
  generate
    if (DATA_TYPE == 64) begin : double_precision
      cmpf_vitis_hls_double_precision_lat_0 core_u (
        .s_axis_a_tvalid         ( 1'b1 ),
        .s_axis_a_tdata          ( lhs_r ),
        .s_axis_b_tvalid         ( 1'b1 ),
        .s_axis_b_tdata          ( rhs_r ),
        .s_axis_operation_tvalid ( 1'b1 ),
        .s_axis_operation_tdata  ( opcode ),
        .m_axis_result_tvalid    ( ),
        .m_axis_result_tdata     ( ip_result )
      );
    end else begin : single_precision
      cmpf_vitis_hls_single_precision_lat_0 core_u (
        .s_axis_a_tvalid         ( 1'b1 ),
        .s_axis_a_tdata          ( lhs_r ),
        .s_axis_b_tvalid         ( 1'b1 ),
        .s_axis_b_tdata          ( rhs_r ),
        .s_axis_operation_tvalid ( 1'b1 ),
        .s_axis_operation_tdata  ( opcode ),
        .m_axis_result_tvalid    ( ),
        .m_axis_result_tdata     ( ip_result )
      );
    end
  endgenerate

  assign result = ip_result[0] ^ is_complemented;

endmodule