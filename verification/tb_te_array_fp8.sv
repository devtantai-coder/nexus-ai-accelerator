`timescale 1ns/1ps
// =============================================================================
// Testbench: te_array PE_MODE=2 — FP8 systolic GEMM (E4M3, block scale 2^3)
// Golden: per-PE sequential accumulation with the composed FP8 MAC golden
// (exact FP8->BF16 convert + exact BF16 product + single RN-even rounding),
// accumulator rounded to FP32 every cycle. Comparison is bit-exact.
// =============================================================================
module tb_te_array_fp8;

    `include "vectors/fp8_array_vectors.vh"

    localparam int W_IN  = 8;
    localparam int W_ACC = 32;
    localparam int KMAX  = 64;

    logic                    clk = 1'b0;
    logic                    rst_n = 1'b0;
    logic                    start, drain, clear, in_valid;
    logic [$clog2(KMAX)-1:0] k_steps;
    logic [F8N*W_IN-1:0]     a_in, b_in;
    wire                     busy, compute_done, out_valid, done;
    wire  [$clog2(F8N)-1:0]  out_row;
    wire  [F8N*W_ACC-1:0]    d_out;

    te_array #(.N(F8N), .W_IN(W_IN), .W_ACC(W_ACC), .KMAX(KMAX),
               .PE_MODE(2)) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .k_steps(k_steps), .drain(drain), .clear(clear),
        .busy(busy), .compute_done(compute_done),
        .in_valid(in_valid), .a_in(a_in), .b_in(b_in),
        .fp8_mode(1'b0), .fp8_scale_a(F8SCALE), .fp8_scale_b(F8SCALE),
        .out_valid(out_valid), .out_row(out_row), .d_out(d_out), .done(done)
    );

    always #5 clk = ~clk;

    integer got [0:F8N-1][0:F8N-1];
    integer i, j, k, rows_seen, errors;

    task automatic drive(input integer kk);
        integer ii;
        begin
            for (ii = 0; ii < F8N; ii++) begin
                a_in[ii*W_IN +: W_IN] <= f8a[ii][kk];
                b_in[ii*W_IN +: W_IN] <= f8b[kk][ii];
            end
        end
    endtask

    task automatic run_gemm;
        begin
            @(posedge clk);
            start   <= 1'b1;
            k_steps <= F8K[$clog2(KMAX)-1:0];
            @(posedge clk);
            start <= 1'b0;
            for (k = 0; k < F8K; k++) begin
                in_valid <= 1'b1;
                drive(k);
                @(posedge clk);
            end
            in_valid <= 1'b0;
            a_in     <= '0;
            b_in     <= '0;
            wait (compute_done === 1'b1);
            @(posedge clk);
            drain <= 1'b1;
            @(posedge clk);
            drain <= 1'b0;
            rows_seen = 0;
            while (rows_seen < F8N) begin
                @(posedge clk);
                if (out_valid) begin
                    for (j = 0; j < F8N; j++)
                        got[out_row][j] = $signed(d_out[j*W_ACC +: W_ACC]);
                    rows_seen = rows_seen + 1;
                end
            end
            wait (busy === 1'b0);
        end
    endtask

    initial begin
        start = 0; drain = 0; clear = 0; in_valid = 0;
        k_steps = 0; a_in = '0; b_in = '0;
        errors = 0;
        rst_n = 1'b0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        run_gemm;

        for (i = 0; i < F8N; i++)
            for (j = 0; j < F8N; j++)
                if (got[i][j] !== $signed(f8g[i][j])) begin
                    errors = errors + 1;
                    if (errors <= 6)
                        $display("  MISMATCH [%0d][%0d]: got 0x%08X want 0x%08X",
                                 i, j, got[i][j], f8g[i][j]);
                end
        $display("--------------------------------------------------");
        if (errors == 0)
            $display("TE_ARRAY_FP8: ALL %0d RESULTS BIT-EXACT — PASS", F8N*F8N);
        else
            $display("TE_ARRAY_FP8: FAIL (%0d mismatches)", errors);
        $finish;
    end

    initial begin
        #1_000_000;
        $display("[FAIL] TE_ARRAY_FP8: timeout watchdog");
        $finish;
    end

endmodule
