`timescale 1ns/1ps
// =============================================================================
// Testbench: te_array (NEXUS Tensor Engine systolic core)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §4, §25
//
// Test 1: deterministic all-ones (A=1[8x16], B=1[16x8] -> C=16 everywhere).
// Test 2: random signed operands, golden model computed in TB.
// Test 3: immediate back-to-back run (verifies clear-on-read drain).
// =============================================================================
module tb_te_array;

    localparam int N     = 8;
    localparam int W_IN  = 8;
    localparam int W_ACC = 32;
    localparam int K     = 16;
    localparam int KMAX  = 16384;

    logic                    clk = 1'b0;
    logic                    rst_n = 1'b0;
    logic                    start, drain, clear, in_valid;
    logic [$clog2(KMAX)-1:0] k_steps;
    logic [N*W_IN-1:0]       a_in, b_in;
    wire                     busy, compute_done, out_valid, done;
    wire  [$clog2(N)-1:0]    out_row;
    wire  [N*W_ACC-1:0]      d_out;

    te_array #(.N(N), .W_IN(W_IN), .W_ACC(W_ACC), .KMAX(KMAX)) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .k_steps(k_steps), .drain(drain), .clear(clear),
        .busy(busy), .compute_done(compute_done),
        .in_valid(in_valid), .a_in(a_in), .b_in(b_in),
        .out_valid(out_valid), .out_row(out_row), .d_out(d_out), .done(done)
    );

    always #5 clk = ~clk;   // 100 MHz

    // matrices
    reg signed [W_IN-1:0] A [0:N-1][0:K-1];
    reg signed [W_IN-1:0] B [0:K-1][0:N-1];
    integer               C [0:N-1][0:N-1];
    integer               got [0:N-1][0:N-1];

    integer errors;
    integer i, j, k, rows_seen;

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
            // Non-blocking: data settles after this timestep, so the DUT
            // deterministically samples column kk at the NEXT posedge.
            for (ii = 0; ii < N; ii++) begin
                a_in[ii*W_IN +: W_IN] <= A[ii][kk];
                b_in[ii*W_IN +: W_IN] <= B[kk][ii];
            end
        end
    endtask

    task automatic run_gemm;
        begin
            // launch
            @(posedge clk);
            start   <= 1'b1;
            k_steps <= K[$clog2(KMAX)-1:0];
            @(posedge clk);
            start <= 1'b0;
            // feed K columns
            for (k = 0; k < K; k++) begin
                in_valid <= 1'b1;
                drive(k);
                @(posedge clk);
            end
            in_valid <= 1'b0;
            a_in     <= '0;
            b_in     <= '0;
            // wait compute flush
            wait (compute_done === 1'b1);
            @(posedge clk);
            drain <= 1'b1;
            @(posedge clk);
            drain <= 1'b0;
            // collect N rows
            rows_seen = 0;
            while (rows_seen < N) begin
                @(posedge clk);
                if (out_valid) begin
                    for (j = 0; j < N; j++)
                        got[out_row][j] = $signed(d_out[j*W_ACC +: W_ACC]);
                    rows_seen = rows_seen + 1;
                end
            end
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
                            $display("  MISMATCH [%0d][%0d]: got %0d, expected %0d",
                                     i, j, got[i][j], C[i][j]);
                    end
            errors = errors + e;
            if (e == 0)
                $display("[PASS] %0s  (C[0][0]=%0d, C[%0d][%0d]=%0d)", name,
                         C[0][0], N-1, N-1, C[N-1][N-1]);
            else
                $display("[FAIL] %0s  (%0d mismatches)", name, e);
        end
    endtask

    initial begin
        $dumpfile("te_array.vcd");
        $dumpvars(1, dut);
        start = 0; drain = 0; clear = 0; in_valid = 0;
        k_steps = 0; a_in = '0; b_in = '0;
        errors = 0;

        // reset
        rst_n = 1'b0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        // ---------------- Test 1: all ones ----------------
        for (i = 0; i < N; i++)
            for (k = 0; k < K; k++) A[i][k] = 8'sd1;
        for (k = 0; k < K; k++)
            for (j = 0; j < N; j++) B[k][j] = 8'sd1;
        golden;
        run_gemm;
        check_and_report("T1 all-ones 8x16x8");

        // ---------------- Test 2: random ----------------
        for (i = 0; i < N; i++)
            for (k = 0; k < K; k++) A[i][k] = $urandom_range(15) - 8;  // -8..7
        for (k = 0; k < K; k++)
            for (j = 0; j < N; j++) B[k][j] = $urandom_range(15) - 8;
        golden;
        run_gemm;
        check_and_report("T2 random signed 8x16x8");

        // ---------------- Test 3: back-to-back ----------------
        for (i = 0; i < N; i++)
            for (k = 0; k < K; k++) A[i][k] = $urandom_range(31) - 16; // -16..15
        for (k = 0; k < K; k++)
            for (j = 0; j < N; j++) B[k][j] = $urandom_range(31) - 16;
        golden;
        run_gemm;
        check_and_report("T3 back-to-back random 8x16x8");

        $display("--------------------------------------------------");
        if (errors == 0)
            $display("TE_ARRAY: ALL TESTS PASSED");
        else
            $display("TE_ARRAY: FAILED with %0d total mismatches", errors);
        $finish;
    end

    // watchdog
    initial begin
        #1_000_000;
        $display("[FAIL] TE_ARRAY: timeout watchdog");
        $finish;
    end

endmodule
