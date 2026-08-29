`default_nettype none
// =============================================================================
// NEXUS Vector/Attention datapath — FP32 multiplier (fp32_mul)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §6.2
//
// Exact 24x24-bit mantissa product, single RN-even rounding.
// v0 flush rules identical to fp32_addsub / te_bf16_mac.
// =============================================================================
module fp32_mul (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire [31:0] res
);

    localparam logic [31:0] QNAN = 32'h7FC00000;

    wire        sa = a[31];
    wire [7:0]  ea = a[30:23];
    wire [22:0] ma = a[22:0];
    wire        sb = b[31];
    wire [7:0]  eb = b[30:23];
    wire [22:0] mb = b[22:0];

    wire a_zero = (ea == 8'd0);
    wire b_zero = (eb == 8'd0);
    wire a_inf  = (ea == 8'hFF) && (ma == 23'd0);
    wire a_nan  = (ea == 8'hFF) && (ma != 23'd0);
    wire b_inf  = (eb == 8'hFF) && (mb == 23'd0);
    wire b_nan  = (eb == 8'hFF) && (mb != 23'd0);

    wire        r_sign = sa ^ sb;
    wire [23:0] mant_a = {1'b1, ma};
    wire [23:0] mant_b = {1'b1, mb};
    wire [47:0] prod   = mant_a * mant_b;      // exact, [2^46, 2^48)
    wire signed [18:0] pos_sum = ($signed({10'd0, ea}) - 19'sd150)
                               + ($signed({10'd0, eb}) - 19'sd150);

    // msb of prod is always 46 or 47 for normal inputs
    logic [5:0] msb;
    always @(*) begin
        msb = 6'd46;
        if (prod[47]) msb = 6'd47;
    end

    wire [23:0] kept  = prod >> (msb - 6'd23);
    wire        guard = prod[msb - 6'd24];
    wire        roundb= prod[msb - 6'd25];
    wire        sticky= |(prod & ((48'd1 << (msb - 6'd25)) - 48'd1));

    wire        round_up = guard & (roundb | sticky | kept[0]);
    wire [24:0] mant_r   = {1'b0, kept} + {24'd0, round_up};
    wire        carry    = mant_r[24];
    wire [22:0] frac_fin = carry ? 23'd0 : mant_r[22:0];

    wire signed [19:0] e_final = pos_sum + $signed({14'd0, msb})
                               + (carry ? 20'sd1 : 20'sd0);
    wire signed [19:0] biased  = e_final + 20'sd127;

    logic [31:0] normal_res;
    always @(*) begin
        if (biased >= 20'sd255)
            normal_res = {r_sign, 8'hFF, 23'd0};
        else if (biased <= 20'sd0)
            normal_res = {r_sign, 31'd0};               // underflow flush (v0)
        else
            normal_res = {r_sign, biased[7:0], frac_fin};
    end

    logic [31:0] res_comb;
    always @(*) begin
        if (a_nan | b_nan)
            res_comb = QNAN;
        else if ((a_inf && b_zero) || (b_inf && a_zero))
            res_comb = QNAN;                            // inf * 0
        else if (a_inf | b_inf)
            res_comb = {r_sign, 8'hFF, 23'd0};
        else if (a_zero | b_zero)
            res_comb = {r_sign, 31'd0};
        else
            res_comb = normal_res;
    end

    assign res = res_comb;

endmodule
