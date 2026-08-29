`default_nettype none
// =============================================================================
// NEXUS Vector/Attention datapath — FP32 add/subtract (fp32_addsub)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §6.2 (FA2 datapath)
//
// Same single-rounding field technique proven bit-exact in te_bf16_mac:
// 28-bit field with 3 fractional bits + sticky, both operands normalized
// to 24-bit mantissas, subtraction borrow correction, RN-even packing.
// v0 flush rules identical to te_bf16_mac (denormals in/out flushed,
// default qNaN, overflow -> inf).
// =============================================================================
module fp32_addsub (
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire        sub,     // 1: a - b, 0: a + b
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

    wire sb_eff = sb ^ sub;

    // value = mant × 2^pos
    wire [23:0] mant_a = {1'b1, ma};
    wire [23:0] mant_b = {1'b1, mb};
    wire signed [17:0] pos_a = $signed({10'd0, ea}) - 18'sd150;
    wire signed [17:0] pos_b = $signed({10'd0, eb}) - 18'sd150;

    // ------------------------------------------------------------------
    // Alignment field (28 bits, LSB weight 2^(pos_big-3))
    // ------------------------------------------------------------------
    wire a_ge = (pos_a >= pos_b);
    wire [23:0] big_mant   = a_ge ? mant_a : mant_b;
    wire [23:0] small_mant = a_ge ? mant_b : mant_a;
    wire signed [17:0] sh  = a_ge ? (pos_a - pos_b) : (pos_b - pos_a);
    wire big_sign   = a_ge ? sa      : sb_eff;
    wire small_sign = a_ge ? sb_eff  : sa;
    wire eff_sub    = big_sign ^ small_sign;
    wire signed [17:0] pos_big = a_ge ? pos_a : pos_b;

    wire [27:0] big_field = {1'b0, big_mant, 3'b0};

    logic [27:0] small_field;
    logic        small_sticky;
    always @(*) begin
        if (sh >= 18'sd27) begin                    // 24-bit mantissa + 3 frac
            small_field  = 28'd0;
            small_sticky = |small_mant;
        end else if (sh >= 18'sd3) begin
            small_field  = small_mant >> (sh - 18'sd3);
            small_sticky = (sh == 18'sd3) ? 1'b0
                         : |(small_mant & ((24'd1 << (sh - 18'sd3)) - 24'd1));
        end else begin
            small_field  = small_mant << (18'sd3 - sh);
            small_sticky = 1'b0;
        end
    end

    wire [28:0] sum_add = {1'b0, big_field} + {1'b0, small_field};
    wire [28:0] sum_sub = {1'b0, big_field} - {1'b0, small_field};
    wire big_ge_small = (big_field >= small_field);

    logic [28:0] sum_mag;
    logic        res_sign;
    logic        sticky_eff;
    logic        small_is_bigger;
    always @(*) begin
        small_is_bigger = 1'b0;
        if (!eff_sub) begin
            sum_mag    = sum_add;
            res_sign   = big_sign;
            sticky_eff = small_sticky;
        end else if (big_ge_small) begin
            if (small_sticky && (sum_sub != 29'd0)) begin
                sum_mag    = sum_sub - 29'd1;
                sticky_eff = 1'b1;
            end else begin
                sum_mag    = sum_sub;
                sticky_eff = 1'b0;
            end
            res_sign = big_sign;
        end else begin
            sum_mag         = {1'b0, small_field} - {1'b0, big_field};
            res_sign        = small_sign;
            sticky_eff      = small_sticky;
            small_is_bigger = 1'b1;
        end
    end

    // ------------------------------------------------------------------
    // Normalize + round
    // ------------------------------------------------------------------
    logic [4:0] msb_idx;
    logic       sum_zero;
    always @(*) begin
        msb_idx  = 5'd0;
        sum_zero = 1'b1;
        for (int i = 28; i >= 0; i--) begin
            if (sum_mag[i] && sum_zero) begin
                msb_idx  = i[4:0];
                sum_zero = 1'b0;
            end
        end
    end

    logic [23:0] kept;
    logic        guard, roundb, sticky_tail;
    always @(*) begin
        if (msb_idx >= 5'd23) begin
            kept       = sum_mag >> (msb_idx - 5'd23);
            guard      = (msb_idx >= 5'd24) ? sum_mag[msb_idx - 5'd24] : 1'b0;
            roundb     = (msb_idx >= 5'd25) ? sum_mag[msb_idx - 5'd25] : 1'b0;
            sticky_tail= sticky_eff
                       | ((msb_idx >= 5'd26)
                          ? (|(sum_mag & ((29'd1 << (msb_idx - 5'd25)) - 29'd1)))
                          : 1'b0);
        end else begin
            kept        = sum_mag << (5'd23 - msb_idx);
            guard       = 1'b0;
            roundb      = 1'b0;
            sticky_tail = sticky_eff;
        end
    end

    wire        round_up = guard & (roundb | sticky_tail | kept[0]);
    wire [24:0] mant_r   = {1'b0, kept} + {24'd0, round_up};
    wire        carry    = mant_r[24];
    wire [22:0] frac_fin = carry ? 23'd0 : mant_r[22:0];

    wire signed [18:0] e_final = pos_big + $signed({13'd0, msb_idx})
                               - 19'sd3 + (carry ? 19'sd1 : 19'sd0);
    wire signed [18:0] biased  = e_final + 19'sd127;

    logic zero_sign;
    always @(*) begin
        if (!eff_sub)
            zero_sign = res_sign;
        else if (small_sticky)
            zero_sign = small_is_bigger ? small_sign : ~big_sign;
        else
            zero_sign = 1'b0;
    end

    logic [31:0] general_res;
    always @(*) begin
        if (sum_zero)
            general_res = {zero_sign, 31'd0};
        else if (biased >= 19'sd255)
            general_res = {res_sign, 8'hFF, 23'd0};
        else if (biased <= 19'sd0)
            general_res = {res_sign, 31'd0};
        else
            general_res = {res_sign, biased[7:0], frac_fin};
    end

    // ------------------------------------------------------------------
    // Special-case mux
    // ------------------------------------------------------------------
    logic [31:0] res_comb;
    always @(*) begin
        if (a_nan | b_nan)
            res_comb = QNAN;
        else if (a_inf | b_inf) begin
            if (a_inf && b_inf)
                res_comb = (sa != sb_eff) ? QNAN : {sa, 8'hFF, 23'd0};
            else if (a_inf)
                res_comb = {sa, 8'hFF, 23'd0};
            else
                res_comb = {sb_eff, 8'hFF, 23'd0};
        end
        else if (a_zero && b_zero)
            res_comb = (sa == sb_eff) ? {sa, 31'd0} : 32'h0;
        else if (a_zero)
            res_comb = b_zero ? {sb_eff, 31'd0} : {sb_eff, b[30:0]};
        else if (b_zero)
            res_comb = a_zero ? {sa, 31'd0} : {sa, a[30:0]};
        else
            res_comb = general_res;
    end

    assign res = res_comb;

endmodule
