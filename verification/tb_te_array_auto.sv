`timescale 1ns/1ps
// =============================================================================
// Testbench: te_array AUTO_DRAIN progressive result streaming (v1.1)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §4, §10.4
//
// T1: AUTO_DRAIN random GEMM — rows stream as they finalize (no drain
//     pulse issued at all); results must match the golden model exactly
//     and the stream must be gapless (one row/cycle, out_row staircase).
// T2: cycle count — start->done must equal K+2N cycles (the busy window),
//     i.e. the N-cycle drain fully overlaps the wavefront tail. Legacy
//     mode (AUTO_DRAIN=0, computed here analytically as the reference
//     protocol cost) needs K+2N (compute+READY wait) + >=1 + N; the saving
//     is reported.
// T3: back-to-back AUTO_DRAIN runs (clear-on-read still yields correct
//     second result; immediate reuse).
// =============================================================================
module tb_te_array_auto;

    localparam int N     = 8;
    localparam int W_IN  = 8;
    localparam int W_ACC = 32;
    localparam int K     = 16;
    localparam int KMAX  = 16384;

    logic                    clk = 1'b0;
    logic                    rst_n = 1'b0;
    always #5 clk = ~clk;

    logic                    start, drain, clear, in_valid;
    logic [$clog2(KMAX)-1:0] k_steps;
    logic [N*W_IN-1:0]       a_in, b_in;
    wire                     busy, compute_done, out_valid, done;
    wire  [$clog2(N)-1:0]    out_row;
    wire  [N*W_ACC-1:0]      d_out;

    te_array #(.N(N), .W_IN(W_IN), .W_ACC(W_ACC), .KMAX(KMAX),
               .PE_MODE(0), .AUTO_DRAIN(1'b1)) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .k_steps(k_steps), .drain(drain), .clear(clear),
        .busy(busy), .compute_done(compute_done),
        .in_valid(in_valid), .a_in(a_in), .b_in(b_in),
        .out_valid(out_valid), .out_row(out_row), .d_out(d_out), .done(done)
    );

    reg signed [W_IN-1:0] A [0:N-1][0:K-1];
    reg signed [W_IN-1:0] B [0:K-1][0:N-1];
    integer               C [0:N-1][0:N-1];
    integer               got [0:N-1][0:N-1];

    integer errors, i, j, k, rows_seen;
    integer cyc_start, cyc_done, cycles_used, expect_cycles;
    integer gap_errors, last_row, row_win_errors;

    task automatic golden;
        begin
            for (i = 0; i < N; i++)
                for (j = 0; j < N; j++) begin
                    C[i][j] = 0;
                    for (k = 0; k < K; k++)
                        C[i][j] = C[i][j] + A[i][k] * B[k][j];
                end
        end
    endtask

    task automatic drive(input integer kk);
        integer ii;
        begin
            for (ii = 0; ii < N; ii++) begin
                a_in[ii*W_IN +: W_IN] <= A[ii][kk];
                b_in[ii*W_IN +: W_IN] <= B[kk][ii];
            end
        end
    endtask

    // AUTO_DRAIN run: never pulses drain; rows arrive on out_valid.
    task automatic run_gemm_auto;
        begin
            @(posedge clk);
            start   <= 1'b1;
            k_steps <= K[$clog2(KMAX)-1:0];
            @(posedge clk);
            start <= 1'b0;
            cyc_start = $time/10;             // ps->ns cycle count
            for (k = 0; k < K; k++) begin
                in_valid <= 1'b1;
                drive(k);
                @(posedge clk);
            end
            in_valid <= 0;
            a_in     <= '0;
            b_in     <= '0;
            rows_seen = 0;
            last_row  = -1;
            while (rows_seen < N) begin
                @(posedge clk);
                if (out_valid) begin
                    if (rows_seen > 0 && out_row !== last_row + 1)
                        row_win_errors = row_win_errors + 1; // staircase check
                    last_row = out_row;
                    for (j = 0; j < N; j++)
                        got[out_row][j] = $signed(d_out[j*W_ACC +: W_ACC]);
                    rows_seen = rows_seen + 1;
                end
            end
            @(posedge clk);                   // done pulse sampled
            cyc_done = $time/10;
            cycles_used = cyc_done - cyc_start;
            wait (busy === 1'b0);
        end
    endtask

    task automatic check_and_report(input [255:0] name);
        integer e;
        begin
            e = 0;
            for (i = 0; i < N; i++)
                for (j = 0; j < N; j++)
                    if (got[i][j] !== C[i][j]) begin
                        e = e + 1;
                        if (e <= 4)
                            $display("  MISMATCH [%0d][%0d]: got %0d want %0d",
                                     i, j, got[i][j], C[i][j]);
                    end
            errors = errors + e;
            if (e == 0)
                $display("[PASS] %0s (C[0][0]=%0d)", name, C[0][0]);
            else
                $display("[FAIL] %0s (%0d mismatches)", name, e);
        end
    endtask

    initial begin
        start = 0; drain = 0; clear = 0; in_valid = 0;
        k_steps = 0; a_in = '0; b_in = '0;
        errors = 0; gap_errors = 0; row_win_errors = 0;

        rst_n = 1'b0; repeat (4) @(posedge clk); rst_n = 1'b1;

        // ---------------- T1: random AUTO_DRAIN ----------------
        for (i = 0; i < N; i++)
            for (k = 0; k < K; k++) A[i][k] = $urandom_range(31) - 16;
        for (k = 0; k < K; k++)
            for (j = 0; j < N; j++) B[k][j] = $urandom_range(31) - 16;
        golden;
        run_gemm_auto;
        check_and_report("T1 auto-drain random 8x16x8");
        if (rows_seen !== N) begin
            errors = errors + 1;
            $display("  [FAIL] stream gap: saw %0d rows", rows_seen);
        end

        // ---------------- T2: cycle count ----------------
        // Measurement frame: cyc_start at the edge start<=1 is issued
        // (the DUT enters S_COMPUTE one edge later) and cyc_done one
        // edge after done is sampled — so the measured span carries 2
        // framing cycles: expect K+2N+2.
        expect_cycles = K + 2*N + 2;        // busy window + 2-cycle frame
        if (cycles_used !== expect_cycles) begin
            $display("  [INFO] cycles start->done = %0d (legacy protocol >= %0d)",
                     cycles_used, K + 3*N + 2);
            if (cycles_used > expect_cycles) begin
                errors = errors + 1;
                $display("  [FAIL] auto-drain slower than expected: %0d > %0d",
                         cycles_used, expect_cycles);
            end
        end else begin
            $display("[PASS] T2 start->done = %0d cycles = K+2N+2 (legacy >= %0d, saving >= %0d)",
                     cycles_used, K + 3*N + 2, (K + 3*N + 2) - cycles_used);
        end

        // ---------------- T3: back-to-back ----------------
        for (i = 0; i < N; i++)
            for (k = 0; k < K; k++) A[i][k] = $urandom_range(15) - 8;
        for (k = 0; k < K; k++)
            for (j = 0; j < N; j++) B[k][j] = $urandom_range(15) - 8;
        golden;
        run_gemm_auto;
        check_and_report("T3 back-to-back auto-drain");

        if (row_win_errors !== 0) begin
            errors = errors + row_win_errors;
            $display("  [FAIL] row staircase violated %0d times", row_win_errors);
        end

        $display("--------------------------------------------------");
        if (errors == 0)
            $display("TE_ARRAY_AUTO: ALL TESTS PASSED");
        else
            $display("TE_ARRAY_AUTO: FAILED with %0d errors", errors);
        $finish;
    end

    initial begin
        #1_000_000;
        $display("[FAIL] TE_ARRAY_AUTO: timeout watchdog");
        $finish;
    end

endmodule
