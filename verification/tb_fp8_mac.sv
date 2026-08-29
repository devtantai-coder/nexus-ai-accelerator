`timescale 1ns/1ps
// =============================================================================
// Testbench: te_fp8_mac — FP8 x FP8 + FP32 -> FP32 (composed datapath)
// Golden: composition of the te_fmt_cvt golden (exact FP8->BF16 + E8M0
// scale) and the te_bf16_mac golden (exact product + single RN-even
// rounding), including all special values (NaN/inf/zero, scale overflow
// -> inf, underflow flush). Comparison is bit-exact.
// =============================================================================
module tb_fp8_mac;

    `include "vectors/fp8_mac_vectors.vh"

    logic [7:0]  a_v, b_v, sa_v, sb_v;
    logic        mode_v;
    logic [31:0] acc_v;
    wire  [31:0] res;

    te_fp8_mac dut (
        .a(a_v), .b(b_v), .mode(mode_v),
        .scale_a(sa_v), .scale_b(sb_v),
        .acc(acc_v), .res(res)
    );

    integer i, errors;

    initial begin
        errors = 0;
        for (i = 0; i < F8M_N; i++) begin
            a_v   = f8_a[i];
            b_v   = f8_b[i];
            mode_v = f8_mode[i];
            sa_v  = f8_sa[i];
            sb_v  = f8_sb[i];
            acc_v = f8_acc[i];
            #1;
            if (res !== f8_res[i]) begin
                errors = errors + 1;
                if (errors <= 8)
                    $display("MISMATCH a=0x%02X b=0x%02X mode=%0b sa=0x%02X sb=0x%02X acc=0x%08X: got 0x%08X golden 0x%08X",
                             a_v, b_v, mode_v, sa_v, sb_v, acc_v, res,
                             f8_res[i]);
            end
        end
        $display("--------------------------------------------------");
        if (errors == 0)
            $display("FP8_MAC: ALL %0d VECTORS BIT-EXACT — PASS", F8M_N);
        else
            $display("FP8_MAC: FAIL (%0d mismatches)", errors);
        $finish;
    end

    initial begin
        #500_000;
        $display("[FAIL] FP8_MAC: timeout");
        $finish;
    end

endmodule
