`default_nettype none
// =============================================================================
// NEXUS Attention datapath — fixed-point exp unit (exp_lut)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §6.2 (FA2), §5 (SFU)
//
// Input : fp32 x (softmax context guarantees x <= 0; x >= 0 clamps to 1.0)
// Output: p_q23 = round(exp(x) * 2^23), unsigned Q1.23 fixed point.
//
// Method: exp(x) = 2^(x*log2e).
//   y = x*log2e in Q6.16 fixed point (21-bit magnitude path, exact-ish mul)
//   i = floor(y), f = y - i in [0,1)
//   2^f from a 32-entry 11-bit LUT + linear interpolation (~2^-11 accuracy)
//   p = 2^f * 2^i by right shift with rounding.
//
// Accuracy: ~2^-10 relative — adequate for v0 softmax probabilities.
// Production replaces this with the §5 SFU (14-bit LUT + Newton-Raphson).
// =============================================================================
module exp_lut (
    input  wire [31:0] x,
    output wire [23:0] p_q23
);

    `include "exp_lut_table.vh"

    // round(log2(e) * 2^14) = 23637 — needs 16 signed bits (15-bit signed
    // wraps negative; that cost one full debug cycle, keep it 16).
    localparam logic signed [15:0] LOG2E_Q14 = 16'sd23637;

    wire        xs     = x[31];
    wire [7:0]  xe     = x[30:23];
    wire [22:0] xm     = x[22:0];
    wire        x_zero = (xe == 8'd0);        // ±0 / flushed denormal
    wire [23:0] mant24 = {1'b1, xm};

    // |x| -> Q6.16.  x*2^16 = mant24 << (xe-134); right-shift amount
    // s = 134 - xe. |x| >= 32 (xe >= 132) clamps to zero-output side.
    wire signed [9:0] s_amt = 10'sd134 - $signed({2'd0, xe});

    logic [20:0] mag_q;
    logic [23:0] shifted, dropped, half;
    always @(*) begin
        mag_q = 21'd0;
        if (xe >= 8'd132) begin
            mag_q = 21'd0;                    // |x| >= 32: exp(x) -> 0 side
        end else if (s_amt < 10'sd25) begin
            shifted = mant24 >> s_amt;
            dropped = mant24 & ((24'd1 << s_amt) - 24'd1);
            half    = 24'd1 << (s_amt - 10'sd1);
            mag_q   = shifted[20:0]
                    + (((dropped > half) || ((dropped == half) && shifted[0]))
                       ? 21'd1 : 21'd0);
        end
    end

    // x >= 0 (incl. ±0) -> clamp exp(x) to 1.0
    wire pos_clamp = x_zero | ~xs;
    // x <= -32 -> exp(x) < 2^-46, rounds to 0 in Q1.23
    wire neg_huge  = xs & ~x_zero & (xe >= 8'd132);

    wire signed [21:0] x_q16 = pos_clamp ? 22'sd0 : -$signed({1'b0, mag_q});
    wire signed [36:0] y_prod = x_q16 * LOG2E_Q14;
    wire signed [22:0] y_q16  = y_prod >>> 14;          // Q6.16
    wire signed [22:0] i_part = y_q16 >>> 16;           // floor(y), <= 0
    wire [15:0] f_q16 = y_q16[15:0];                    // frac in [0, 2^16)

    wire [4:0]  idx   = f_q16[15:11];
    wire [4:0]  rem5  = f_q16[10:6];
    wire [10:0] base  = EXP2_LUT[idx*11 +: 11];
    wire [11:0] nxt   = (idx == 5'd31) ? 12'd2048
                                       : {1'b0, EXP2_LUT[(idx + 5'd1)*11 +: 11]};
    wire [15:0] diff  = nxt - {1'b0, base};
    wire [11:0] e2f   = {1'b0, base} + ((diff * rem5) >> 5);  // 2^f × 2^10

    wire [23:0] raw = {e2f, 13'd0};                 // 2^f × 2^23 (< 2^24)
    wire signed [22:0] n_s = -i_part;                   // right-shift count

    logic [23:0] p_comb;
    logic [23:0] shifted_p, dropped_p, half_p;
    always @(*) begin
        if (pos_clamp) begin
            p_comb = 24'd8388608;                       // 1.0 in Q1.23
        end else if (neg_huge || (n_s >= 23'sd25)) begin
            p_comb = 24'd0;                             // exp < 2^-24
        end else if (n_s == 23'sd0) begin
            p_comb = raw;                               // x ~ 0- : 2^f, f ~ 0
        end else begin
            shifted_p = raw >> n_s;
            dropped_p = raw & ((24'd1 << n_s) - 24'd1);
            half_p    = 24'd1 << (n_s - 23'sd1);
            p_comb    = shifted_p
                      + ((dropped_p >= half_p) ? 24'd1 : 24'd0);
        end
    end

    assign p_q23 = p_comb;

endmodule
