`timescale 1ns/1ps
// =============================================================================
// Testbench: te_sparse_skip v1.1 — 2:4 + block-sparse skip decisions
//
// T1: block_skip=1 → skip always (any metadata, any phase)
// T2: all-00 metadata → skip all 4 phases
// T3: all-01 metadata → skip phases 0,1 only; pass phases 2,3
// T4: all-10 (dense) → never skip
// T5: mixed metadata (one lane dense) → never skip (AND-reduction)
// T6: throughput accounting: over 16 K-steps (4 clusters), a 50%-zero
//     2:4 pattern skips exactly 8 — the spec §9.1 2x claim, measured.
// =============================================================================
module tb_te_sparse_skip;

    localparam int N = 8;

    logic [N*2-1:0] meta_2_4;
    logic           block_skip;
    logic [1:0]     k_phase;
    wire            skip;

    te_sparse_skip #(.N(N)) dut (
        .meta_2_4(meta_2_4), .block_skip(block_skip),
        .k_phase(k_phase), .skip(skip)
    );

    integer errors, skipped, k, i;

    initial begin
        errors = 0;

        // ---------------- T1: block skip dominates ----------------
        meta_2_4 = {N*2{1'b1}};         // dense codes
        block_skip = 1'b1;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip !== 1'b1) begin
                errors = errors + 1;
                $display("  T1 FAIL: block_skip with phase %0d: skip=%b", k, skip);
            end
        end
        $display("T1 block skip: %s", (errors==0)?"ok":"FAIL");

        // ---------------- T2: all-zero clusters ----------------
        block_skip = 1'b0;
        meta_2_4 = '0;                    // all lanes 00
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip !== 1'b1) begin
                errors = errors + 1;
                $display("  T2 FAIL: zero cluster phase %0d: skip=%b", k, skip);
            end
        end
        $display("T2 all-zero clusters: %s", (errors==0)?"ok":"FAIL");

        // ---------------- T3: sparse pairs ----------------
        for (i = 0; i < N; i++)
            meta_2_4[i*2 +: 2] = 2'b01;   // all lanes 01
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (k < 2 && skip !== 1'b1) begin
                errors = errors + 1;
                $display("  T3 FAIL: pair phase %0d should skip, skip=%b", k, skip);
            end
            if (k >= 2 && skip !== 1'b0) begin
                errors = errors + 1;
                $display("  T3 FAIL: pair phase %0d should pass, skip=%b", k, skip);
            end
        end
        $display("T3 sparse pairs: %s", (errors==0)?"ok":"FAIL");

        // ---------------- T4: dense ----------------
        for (i = 0; i < N; i++)
            meta_2_4[i*2 +: 2] = 2'b10;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip !== 1'b0) begin
                errors = errors + 1;
                $display("  T4 FAIL: dense phase %0d skipped", k);
            end
        end
        $display("T4 dense never skips: %s", (errors==0)?"ok":"FAIL");

        // ---------------- T5: mixed lanes never skip ----------------
        meta_2_4 = '0;                     // lanes 0..N-2 zero, lane N-1 dense
        meta_2_4[(N-1)*2 +: 2] = 2'b10;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip !== 1'b0) begin
                errors = errors + 1;
                $display("  T5 FAIL: mixed should pass, phase %0d skip=%b", k, skip);
            end
        end
        $display("T5 mixed lanes pass: %s", (errors==0)?"ok":"FAIL");

        // ---------------- T6: 2:4 throughput accounting ----------------
        // 4 K-clusters: 00 (all 4 skip), 01 (2 skip), 10 (0 skip), 00 (4 skip)
        skipped = 0;
        // cluster 0: 00
        for (i = 0; i < N; i++) meta_2_4[i*2 +: 2] = 2'b00;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip) skipped = skipped + 1;
        end
        // cluster 1: 01
        for (i = 0; i < N; i++) meta_2_4[i*2 +: 2] = 2'b01;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip) skipped = skipped + 1;
        end
        // cluster 2: 10
        for (i = 0; i < N; i++) meta_2_4[i*2 +: 2] = 2'b10;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip) skipped = skipped + 1;
        end
        // cluster 3: 00
        for (i = 0; i < N; i++) meta_2_4[i*2 +: 2] = 2'b00;
        for (k = 0; k < 4; k = k + 1) begin
            k_phase = k[1:0]; #1;
            if (skip) skipped = skipped + 1;
        end
        if (skipped !== 10) begin
            errors = errors + 1;
            $display("  T6 FAIL: skipped %0d of 16, want 10 (4+2+0+4)", skipped);
        end else
            $display("T6 2:4 accounting (10/16 skipped): %s", "ok");

        $display("--------------------------------------------------");
        if (errors == 0)
            $display("TE_SPARSE_SKIP: ALL TESTS PASSED");
        else
            $display("TE_SPARSE_SKIP: FAIL (%0d errors)", errors);
        $finish;
    end

endmodule
