`default_nettype none
// =============================================================================
// NEXUS Tensor Engine — FP8 x FP8 + FP32 -> FP32 fused MAC (te_fp8_mac)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §4.2, §8 (FP8 datapath)
//
// Composition of two already-verified blocks (no new arithmetic):
//     te_fmt_cvt(a, scale_a) -> BF16 ┐
//     te_fmt_cvt(b, scale_b) -> BF16 ┴-> te_bf16_mac -> FP32
//
// Rationale: every finite FP8 value converts EXACTLY to BF16 (superset), and
// the E8M0 block scale is a power of two, so the convert stage is lossless
// (only overflow->inf / underflow->flush resolution). The MAC stage is the
// bit-exact te_bf16_mac (exact BF16xBF16 product + single FP32 RN-even
// rounding). This is the v0 FP8 path backing the §2.2 FP8 peak; a native
// FP8 multiplier (half-width, 2x density) is a later optimization.
//
// Modes: 0 = E4M3 (no inf, NaN=0x7F/0xFF), 1 = E5M2 (e=31,m=0 inf / m!=0 NaN).
// Scales: per-operand E8M0 (bias 127), MXFP-class block scaling (§8).
// =============================================================================
module te_fp8_mac (
    input  wire [7:0]  a,         // FP8 operand A
    input  wire [7:0]  b,         // FP8 operand B
    input  wire        mode,      // 0 = E4M3, 1 = E5M2
    input  wire [7:0]  scale_a,   // E8M0 block scale for A
    input  wire [7:0]  scale_b,   // E8M0 block scale for B
    input  wire [31:0] acc,       // FP32 accumulator
    output wire [31:0] res        // FP32 result
);

    wire [15:0] a_bf, b_bf;
    wire        a_nan_cvt, b_nan_cvt;

    te_fmt_cvt u_cvt_a (
        .in(a), .mode(mode), .scale_e8m0(scale_a),
        .out(a_bf), .is_nan(a_nan_cvt)
    );
    te_fmt_cvt u_cvt_b (
        .in(b), .mode(mode), .scale_e8m0(scale_b),
        .out(b_bf), .is_nan(b_nan_cvt)
    );

    te_bf16_mac u_mac (
        .a(a_bf), .b(b_bf), .acc(acc), .res(res)
    );

endmodule
