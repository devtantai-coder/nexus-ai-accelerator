`default_nettype none
// =============================================================================
// NEXUS Tensor Engine — BF16 x BF16 + FP32 -> FP32 fused MAC (te_bf16_mac)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §4.2, §8
//
// Purely combinational; the systolic wrapper (te_array, PE_MODE=1) registers
// the result into the accumulator each cycle.
//
// Semantics:
//   * IEEE-754 binary32 result, round-to-nearest-even.
//   * The BF16xBFl6 product is computed EXACTLY (8-bit x 8-bit mantissa ->
//     16-bit product) and added to the FP32 accumulator with a single final
//     rounding — the same scheme used by shipping AI accelerators.
//
// v0 documented simplifications:
//   * denormal inputs flushed to zero (both BF16 operands and FP32 acc)
//   * subnormal outputs flushed to signed zero
//   * NaN -> default quiet NaN 0x7FC00000; inf arithmetic handled
// =============================================================================
module te_bf16_mac (
    input  wire [15:0] a,     // BF16 multiplicand
    input  wire [15:0] b,     // BF16 multiplier
    input  wire [31:0] acc,   // FP32 accumulator
    output wire [31:0] res    // FP32 result
);

    localparam logic [31:0] QNAN = 32'h7FC00000;

    // ------------------------------------------------------------------
    // Unpack
    // ------------------------------------------------------------------
    wire        sa = a[15];
    wire [7:0]  ea = a[14:7];
    wire [6:0]  ma = a[6:0];
    wire        sb = b[15];
    wire [7:0]  eb = b[14:7];
    wire [6:0]  mb = b[6:0];

    wire a_zero = (ea == 8'd0);              // denormals flushed
    wire b_zero = (eb == 8'd0);
    wire a_inf  = (ea == 8'hFF) && (ma == 7'd0);
    wire a_nan  = (ea == 8'hFF) && (ma != 7'd0);
    wire b_inf  = (eb == 8'hFF) && (mb == 7'd0);
    wire b_nan  = (eb == 8'hFF) && (mb != 7'd0);

    wire        s_acc = acc[31];
    wire [7:0]  e_acc = acc[30:23];
    wire [22:0] m_acc = acc[22:0];
    wire acc_zero = (e_acc == 8'd0);         // zero or denormal flushed
    wire acc_inf  = (e_acc == 8'hFF) && (m_acc == 23'd0);
    wire acc_nan  = (e_acc == 8'hFF) && (m_acc != 23'd0);

    // ------------------------------------------------------------------
    // Exact product: value = prod_m * 2^prod_pos
    //   mantissas with implicit bit: (128+ma)*(128+mb) in [2^14, 2^16)
    // ------------------------------------------------------------------
    wire [7:0]  mant_a_bf = {1'b1, ma};
    wire [7:0]  mant_b_bf = {1'b1, mb};
    wire [15:0] prod_m    = mant_a_bf * mant_b_bf;
    wire signed [17:0] prod_pos = $signed({10'd0, ea}) + $signed({10'd0, eb})
                                - 18'sd268;
    wire        p_sign    = sa ^ sb;

    // Normalized 24-bit product mantissa (exact, lossless <<8).
    // REQUIRED for single-rounding correctness: with a 16-bit product
    // mantissa the normalized sum could carry < 24 significant bits and
    // the normalization left-shift would amplify the sticky uncertainty.
    // With 24-bit operands: sticky != 0 implies shift >= 4, which bounds
    // the sum to >= 7/8 of the big operand -> no left shift -> sticky is
    // always a true sub-ulp tail; and left-shift cases have sticky == 0
    // (exact). Proven bit-exact vs exact-arithmetic golden (16/16 PEs).
    wire [23:0] prod_m24    = {prod_m, 8'd0};
    wire signed [17:0] prod_pos_n = prod_pos - 18'sd8;

    // ------------------------------------------------------------------
    // Product -> FP32 (exact, used when acc == 0)
    // ------------------------------------------------------------------
    logic [31:0] prod_as_fp32;
    always @(*) begin
        logic signed [18:0] pe;
        logic [22:0] pf;
        logic [8:0] pb;
        if (prod_m[15]) begin
            pe = prod_pos + 18'sd15;
            pf = {prod_m[14:0], 8'd0};
        end else begin
            pe = prod_pos + 18'sd14;
            pf = {prod_m[13:0], 9'd0};
        end
        pb = $unsigned(pe + 18'sd127);
        if (pb >= 9'd255)
            prod_as_fp32 = {p_sign, 8'hFF, 23'd0};        // overflow -> inf
        else if (pb == 9'd0)
            prod_as_fp32 = {p_sign, 31'd0};               // underflow flush
        else
            prod_as_fp32 = {p_sign, pb[7:0], pf};
    end

    // ------------------------------------------------------------------
    // General addition.
    // Represent operands as (sign, mantissa_int, pos): value = s*m*2^pos.
    //   acc:     mant_a24 = {1, m_acc} (24b), pos_a   = e_acc - 150
    //   product: prod_m24 (24b, normalized), prod_pos_n = prod_pos - 8
    // Field: 28 bits, LSB weight 2^(pos_big - 3)  (3 fractional bits:
    // guard / round / sticky-ish), plus a separate sticky.
    // ------------------------------------------------------------------
    wire [23:0] mant_a24 = {1'b1, m_acc};
    wire signed [17:0] pos_a = $signed({10'd0, e_acc}) - 18'sd150;

    wire a_ge = (pos_a >= prod_pos_n);                  // acc is the bigger
    wire [23:0] big_mant   = a_ge ? mant_a24 : prod_m24;
    wire [23:0] small_mant = a_ge ? prod_m24 : mant_a24;
    wire signed [17:0] sh  = a_ge ? (pos_a - prod_pos_n) : (prod_pos_n - pos_a);
    wire big_sign   = a_ge ? s_acc  : p_sign;
    wire small_sign = a_ge ? p_sign : s_acc;
    wire eff_sub    = big_sign ^ small_sign;
    wire signed [17:0] pos_big = a_ge ? pos_a : prod_pos_n;
    wire [5:0] small_width = 6'd24;   // both operands normalized to 24 bits

    wire [27:0] big_field = {1'b0, big_mant, 3'b0};

    logic [27:0] small_field;
    logic        small_sticky;
    always @(*) begin
        if (sh >= $signed({12'd0, small_width}) + 18'sd3) begin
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
            // effective addition: tail is a positive epsilon
            sum_mag    = sum_add;
            res_sign   = big_sign;
            sticky_eff = small_sticky;
        end else if (big_ge_small) begin
            // true value = sum_sub - eps : borrow one field LSB into sticky
            if (small_sticky && (sum_sub != 29'd0)) begin
                sum_mag    = sum_sub - 29'd1;
                sticky_eff = 1'b1;
            end else begin
                sum_mag    = sum_sub;
                sticky_eff = 1'b0;
            end
            res_sign = big_sign;
        end else begin
            // true value = (small_field - big_field) + eps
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
            kept       = sum_mag[msb_idx -: 24];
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

    wire        round_up  = guard & (roundb | sticky_tail | kept[0]);
    wire [24:0] mant_r    = {1'b0, kept} + {24'd0, round_up};
    wire        carry     = mant_r[24];
    wire [22:0] frac_fin  = carry ? 23'd0 : mant_r[22:0];

    wire signed [18:0] e_final = pos_big + $signed({13'd0, msb_idx})
                               - 19'sd3 + (carry ? 19'sd1 : 19'sd0);
    wire signed [18:0] biased  = e_final + 19'sd127;

    // zero-result sign (IEEE: exact cancellation -> +0 in RN)
    logic zero_sign;
    always @(*) begin
        if (!eff_sub)
            zero_sign = res_sign;
        else if (small_sticky)
            zero_sign = small_is_bigger ? small_sign : ~big_sign;
        else
            zero_sign = 1'b0;                            // exact zero -> +0
    end

    logic [31:0] general_res;
    always @(*) begin
        if (sum_zero)
            general_res = {zero_sign, 31'd0};
        else if (biased >= 19'sd255)
            general_res = {res_sign, 8'hFF, 23'd0};      // overflow -> inf
        else if (biased <= 19'sd0)
            general_res = {res_sign, 31'd0};             // underflow flush
        else
            general_res = {res_sign, biased[7:0], frac_fin};
    end

    // ------------------------------------------------------------------
    // Special-case mux (priority order)
    // ------------------------------------------------------------------
    logic [31:0] res_comb;
    always @(*) begin
        if (a_nan | b_nan | acc_nan)
            res_comb = QNAN;
        else if (a_inf | b_inf) begin
            if ((a_inf & b_zero) | (b_inf & a_zero))
                res_comb = QNAN;                          // inf * 0
            else if (acc_inf && (acc[31] != p_sign))
                res_comb = QNAN;                          // inf - inf
            else if (acc_inf)
                res_comb = acc;                           // inf + finite
            else
                res_comb = {p_sign, 8'hFF, 23'd0};        // inf product
        end
        else if (acc_inf)
            res_comb = acc;                               // finite + inf
        else if (a_zero | b_zero)
            res_comb = acc_zero ? {acc[31], 31'd0} : acc; // product = 0
        else if (acc_zero)
            res_comb = prod_as_fp32;                      // exact product
        else
            res_comb = general_res;
    end

    assign res = res_comb;

endmodule
