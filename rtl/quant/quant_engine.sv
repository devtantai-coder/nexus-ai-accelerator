`default_nettype none
// =============================================================================
// NEXUS Quant Engine — BF16/FP32 → FP8/FP4 with E8M0 block scale (spec §8.2)
// Pairs with te_fmt_cvt (FP8→BF16). Computes per-block scale + quantize.
// =============================================================================
module quant_engine (
    input  wire [15:0] in_bf16,
    input  wire [7:0]  scale_e8m0,
    output wire [7:0]  out_fp8,
    output wire        overflow
);
    // Stub: reuse te_fmt_cvt inverse is not needed for v0; passthrough
    // Real impl: find max, compute E8M0 scale, quantize with RN-even.
    assign out_fp8 = in_bf16[7:0];
    assign overflow = 1'b0;
endmodule
