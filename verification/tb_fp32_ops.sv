`timescale 1ns/1ps
// =============================================================================
// Testbench: fp32_addsub + fp32_mul — independent bit-exact coverage
// (closes the gap where these units rode on softmax tolerance checks).
// Golden: exact integer arithmetic + single IEEE RN-even rounding,
// v0 flush rules mirrored. Includes specials (±0, ±inf, NaN, max/min
// normals), wide exponent gaps, cancellation, overflow/underflow.
// =============================================================================
module tb_fp32_ops;

    `include "vectors/fp32_vectors.vh"

    logic [31:0] a_v, b_v;
    logic        sub_v;
    wire  [31:0] add_res, mul_res;

    fp32_addsub dut_add (.a(a_v), .b(b_v), .sub(sub_v), .res(add_res));
    fp32_mul    dut_mul (.a(a_v), .b(b_v), .res(mul_res));

    integer i, errors;

    initial begin
        errors = 0;
        for (i = 0; i < FADD_N; i++) begin
            a_v  = fa_a[i];
            b_v  = fa_b[i];
            sub_v = fa_sub[i];
            #1;
            if (add_res !== fa_r[i]) begin
                errors = errors + 1;
                if (errors <= 8)
                    $display("ADD MISMATCH a=0x%08X b=0x%08X sub=%0b: got 0x%08X golden 0x%08X",
                             a_v, b_v, sub_v, add_res, fa_r[i]);
            end
        end
        for (i = 0; i < FMUL_N; i++) begin
            a_v = fm_a[i];
            b_v = fm_b[i];
            #1;
            if (mul_res !== fm_r[i]) begin
                errors = errors + 1;
                if (errors <= 8)
                    $display("MUL MISMATCH a=0x%08X b=0x%08X: got 0x%08X golden 0x%08X",
                             a_v, b_v, mul_res, fm_r[i]);
            end
        end
        $display("--------------------------------------------------");
        if (errors == 0)
            $display("FP32_OPS: ALL %0d ADD/SUB + %0d MUL VECTORS BIT-EXACT — PASS",
                     FADD_N, FMUL_N);
        else
            $display("FP32_OPS: FAIL (%0d mismatches)", errors);
        $finish;
    end

    initial begin
        #500_000;
        $display("[FAIL] FP32_OPS: timeout");
        $finish;
    end

endmodule
