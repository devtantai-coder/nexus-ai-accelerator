`timescale 1ns/1ps
// =============================================================================
// Testbench: te_fmt_cvt (FP8 E4M3/E5M2 -> BF16 with E8M0 block scale)
// Exhaustive: all 512 FP8 codes at scale 1.0 + directed scale corners.
// Comparison is bit-exact against the exact-arithmetic golden.
// =============================================================================
module tb_te_fmt_cvt;

    `include "vectors/fmt_vectors.vh"

    logic [7:0]  in_v;
    logic        mode_v;
    logic [7:0]  scale_v;
    wire  [15:0] out_w;
    wire         nan_w;

    te_fmt_cvt dut (
        .in(in_v), .mode(mode_v), .scale_e8m0(scale_v),
        .out(out_w), .is_nan(nan_w)
    );

    integer i, errors;

    initial begin
        errors = 0;
        for (i = 0; i < CVT_N; i++) begin
            in_v    = cvt_in[i];
            mode_v  = cvt_mode[i];
            scale_v = cvt_scale[i];
            #1;
            if (out_w !== cvt_out[i]) begin
                errors = errors + 1;
                if (errors <= 8)
                    $display("MISMATCH in=0x%02X mode=%0b scale=0x%02X: got 0x%04X golden 0x%04X",
                             in_v, mode_v, scale_v, out_w, cvt_out[i]);
            end
        end
        $display("--------------------------------------------------");
        if (errors == 0)
            $display("TE_FMT_CVT: ALL %0d VECTORS BIT-EXACT — PASS", CVT_N);
        else
            $display("TE_FMT_CVT: FAIL (%0d/%0d mismatches)", errors, CVT_N);
        $finish;
    end

    initial begin
        #100_000;
        $display("[FAIL] TE_FMT_CVT: timeout");
        $finish;
    end

endmodule
