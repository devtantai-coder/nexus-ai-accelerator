`default_nettype none
// =============================================================================
// NEXUS Quant/Format Engine — FP8 -> BF16 converter with E8M0 block scale
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §4.2, §8 (te_fmt_cvt)
//
// Formats in:  FP8 E4M3 (mode=0), FP8 E5M2 (mode=1)
// Scale:       MXFP-class E8M0 (pure power of two, bias 127) — matches the
//              per-block scaling of §8 (scale_mode 4/5).
// Format out:  BF16.
//
// Guarantees (v0):
//   * every finite FP8 value converts EXACTLY (BF16 is a superset), incl.
//     FP8 subnormals (renormalized into BF16 normals)
//   * E4M3: 0x7F/0xFF = NaN (no inf in E4M3); E5M2: e=31,m=0 inf / m!=0 NaN
//   * scale overflow  -> signed inf ; scale underflow -> signed zero (flush)
//   * NaN preserves sign, reported on is_nan
// =============================================================================
module te_fmt_cvt (
    input  wire [7:0]  in,         // FP8 operand
    input  wire        mode,       // 0 = E4M3, 1 = E5M2
    input  wire [7:0]  scale_e8m0, // block scale (E8M0, bias 127)
    output wire [15:0] out,        // BF16 result
    output wire        is_nan
);

    wire       s  = in[7];
    wire [4:0] e5 = in[6:2];       // E5M2 exponent
    wire [3:0] e4 = in[6:3];       // E4M3 exponent
    wire [2:0] m3 = in[2:0];       // E4M3 mantissa
    wire [1:0] m2 = in[1:0];       // E5M2 mantissa

    // ------------------------------------------------------------------
    // E4M3 decode (bias 7). Subnormals renormalized exactly.
    // ------------------------------------------------------------------
    wire e4_zero = (e4 == 4'd0) && (m3 == 3'd0);
    wire e4_nan  = (e4 == 4'hF) && (m3 == 3'd7);
    wire [1:0] b3 = m3[2] ? 2'd2 : (m3[1] ? 2'd1 : 2'd0);  // leading bit

    logic [8:0] e4_biased;         // BF16 biased exponent (pre-scale)
    logic [6:0] e4_frac;
    always @(*) begin
        if (e4 == 4'd0) begin      // subnormal: value = m3 * 2^-9
            e4_biased = 9'd118 + {7'd0, b3};
            e4_frac   = ((m3 - (3'd1 << b3)) << (4'd7 - {2'd0, b3}));
        end else begin             // normal: value = 1.m3 * 2^(e4-7)
            e4_biased = 9'd120 + {5'd0, e4};
            e4_frac   = {m3, 4'd0};
        end
    end

    // ------------------------------------------------------------------
    // E5M2 decode (bias 15)
    // ------------------------------------------------------------------
    wire e5_zero = (e5 == 5'd0) && (m2 == 2'd0);
    wire e5_inf  = (e5 == 5'h1F) && (m2 == 2'd0);
    wire e5_nan  = (e5 == 5'h1F) && (m2 != 2'd0);
    wire b2 = m2[1];

    logic [8:0] e5_biased;
    logic [6:0] e5_frac;
    always @(*) begin
        if (e5 == 5'd0) begin      // subnormal: value = m2 * 2^-16
            e5_biased = 9'd111 + {8'd0, b2};
            e5_frac   = ((m2 - (2'd1 << b2)) << (4'd7 - {3'd0, b2}));
        end else begin             // normal: value = 1.m2 * 2^(e5-15)
            e5_biased = 9'd112 + {4'd0, e5};
            e5_frac   = {m2, 5'd0};
        end
    end

    // ------------------------------------------------------------------
    // Mode select + E8M0 scale (power-of-two exponent add)
    // ------------------------------------------------------------------
    wire sel_nan  = mode ? e5_nan  : e4_nan;
    wire sel_zero = mode ? e5_zero : e4_zero;
    wire sel_inf  = mode ? e5_inf  : 1'b0;
    wire [8:0] biased0 = mode ? e5_biased : e4_biased;
    wire [6:0] frac0   = mode ? e5_frac   : e4_frac;

    wire signed [9:0] biased1 = $signed({1'b0, biased0})
                              + $signed({2'd0, scale_e8m0}) - 10'sd127;

    logic [15:0] out_comb;
    always @(*) begin
        if (sel_nan)
            out_comb = {s, 8'hFF, 7'h40};      // default qNaN, sign kept
        else if (sel_zero)
            out_comb = {s, 15'd0};
        else if (sel_inf)
            out_comb = {s, 8'hFF, 7'd0};
        else if (biased1 >= 10'sd255)
            out_comb = {s, 8'hFF, 7'd0};       // scale overflow -> inf
        else if (biased1 <= 10'sd0)
            out_comb = {s, 15'd0};             // underflow flush (v0)
        else
            out_comb = {s, biased1[7:0], frac0};
    end

    assign out    = out_comb;
    assign is_nan = sel_nan;

endmodule
