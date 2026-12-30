// fptosi (float32 to int32, rounding toward zero), as Vitis HLS 2025.2
// implements it (its library routine `generic_cast_IEEE754`, which it
// schedules in 3 stages at 4 ns): the exponent gives a shift, the shift scales
// the significand to the integer's magnitude, and the sign negates it. The
// registers are at the input and between the stages, so the latency is 3.
// Out-of-range inputs (NaN, infinities, magnitudes of 2^31 or more), for which
// C leaves the result undefined, give an unspecified result.
module fptosi #(
    parameter DATA_TYPE = 32
)(
    input  wire                    clk,
    input  wire                    rst,
    input  wire [DATA_TYPE-1:0]    ins,
    input  wire                    ins_valid,
    input  wire                    outs_ready,

    output wire [DATA_TYPE-1:0]    outs,
    output wire                    outs_valid,
    output wire                    ins_ready
);

    // -----------------------------------------------------
    // Parameter check
    // -----------------------------------------------------
    initial begin
        if (DATA_TYPE != 32)
            $fatal("fptosi only supports 32-bit floating point inputs and outputs.");
    end

    wire oehb_ready;
    wire buff_valid;

    // Input register.
    reg [31:0] ins_r;

    // Stage 1: the exponent minus its bias (127), in 9 bits (adding 385, which
    // is 2^9 - 127), whose sign bit tells whether the magnitude is below 1 (a
    // right shift); the shift amount, 127 - exponent for a right shift,
    // exponent - 127 otherwise.
    wire [8:0] unbiased_exp       = {1'b0, ins_r[30:23]} + 9'd385;
    wire       is_right_shift     = unbiased_exp[8];
    wire [7:0] right_shift_amount = 8'd127 - ins_r[30:23];
    wire [8:0] shift_amount       = is_right_shift ? {right_shift_amount[7], right_shift_amount}
                                                   : unbiased_exp;
    reg        sign_1, is_right_shift_1;
    reg  [8:0] shift_amount_1;
    // The significand with its implicit 1, and a 0 below it, which scales it
    // by 2^24.
    reg [24:0] significand_1;

    // Stage 2: the significand shifted, of which the integer part (the bits 55
    // to 24) is the magnitude.
    wire [78:0] significand_79 = {54'b0, significand_1};
    wire [78:0] shifted = is_right_shift_1 ? significand_79 >> shift_amount_1
                                           : significand_79 << shift_amount_1;
    reg        sign_2;
    reg [31:0] magnitude_2;

    // Stage 3.
    assign outs = sign_2 ? 32'd0 - magnitude_2 : magnitude_2;

    always @(posedge clk) begin
        if (oehb_ready) begin
            ins_r            <= ins;
            sign_1           <= ins_r[31];
            significand_1    <= {1'b1, ins_r[22:0], 1'b0};
            is_right_shift_1 <= is_right_shift;
            shift_amount_1   <= shift_amount;
            sign_2           <= sign_1;
            magnitude_2      <= shifted[55:24];
        end
    end

    // -----------------------------------------------------
    // Delay buffer (LATENCY-1 = 2)
    // -----------------------------------------------------
    delay_buffer #(
        .SIZE(2)
    ) delay_buffer_inst (
        .clk       (clk),
        .rst       (rst),
        .valid_in  (ins_valid),
        .ready_in  (oehb_ready),
        .valid_out (buff_valid)
    );

    // -----------------------------------------------------
    // Output OEHB
    // -----------------------------------------------------
    wire [31:0] oehb_dataOut;

    oehb #(
        .DATA_TYPE(DATA_TYPE)
    ) oehb_inst (
        .clk        (clk),
        .rst        (rst),
        .ins_valid  (buff_valid),
        .outs_ready (outs_ready),
        .outs_valid (outs_valid),
        .ins_ready  (oehb_ready),
        .ins        (32'd0),
        .outs       (oehb_dataOut)
    );

    assign ins_ready = oehb_ready;

endmodule
