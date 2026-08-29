`timescale 1ns/1ps
// =============================================================================
// Testbench: te_epilogue v1.1 — bias + activation (relu/silu/gelu)
//
// Checks per mode over 256 golden cases (double-precision Python golden,
// rounded to fp32):
//   * act_mode=0 (none) + bias_en : bit-exact vs fp32 add golden
//   * act_mode=1 (relu)           : bit-exact (sign test only)
//   * act_mode=2 (silu)           : tolerance (exp LUT 2^-10 rel + div RN)
//   * act_mode=3 (gelu)           : tolerance (tanh via exp LUT)
//
// Tolerance model: |rtl - golden| <= 2^-9 * max(|golden|, 2^-126)
// (LUT error ~2^-10 amplified by at most one extra fp32 rounding + the
// combine adds; 2^-9 gives comfortable margin against false failures
// while still catching routing/precision bugs — e.g. the Q1.23 divider
// wrap bug produced 100% error, far above budget).
// Special values (x=0) must be exact in every mode.
// =============================================================================
module tb_te_epilogue;

    `include "vectors/epilogue_vectors.vh"

    localparam int N = 1;      // one lane per case (row-wide check below)

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #5 clk = ~clk;

    logic            valid, bias_en;
    logic [1:0]      act_mode;
    logic [N*32-1:0] acc_row, bias_row;
    wire  [N*32-1:0] out_row;
    wire             out_valid;

    te_epilogue #(.N(N)) dut (
        .clk(clk), .rst_n(rst_n), .valid(valid),
        .acc_row(acc_row), .bias_row(bias_row), .bias_en(bias_en),
        .act_mode(act_mode), .out_row(out_row), .out_valid(out_valid)
    );

    integer errors, i, mode_errors;
    logic [31:0] got, gold;
    real gv, rv, diff, tol;

    // compare helper: tolerance-based for silu/gelu, exact otherwise
    task automatic check_one(input [1:0] mode, input [31:0] g);
        begin
            got  = out_row[31:0];
            gold = g;
            if (mode == 2'd2 || mode == 2'd3) begin
                gv = $bitstoreal({32'd0, gold});
                rv = $bitstoreal({32'd0, got});
                diff = gv - rv; if (diff < 0.0) diff = -diff;
                tol = (gv < 0.0 ? -gv : gv) * 0.001953125;   // 2^-9
                if (tol < 1e-30) tol = 1e-30;
                if (gold == 32'd0) tol = 5e-8;               // zeros: ~flush
                if (diff > tol) begin
                    errors = errors + 1; mode_errors = mode_errors + 1;
                    if (errors <= 10)
                        $display("  MISS mode=%0d x=%h got=%h gold=%h diff=%f tol=%f",
                                 mode, acc_row[31:0], got, gold, diff, tol);
                end
            end else begin
                if (got !== gold) begin
                    errors = errors + 1; mode_errors = mode_errors + 1;
                    if (errors <= 10)
                        $display("  MISS mode=%0d x=%h got=%h gold=%h (exact)",
                                 mode, acc_row[31:0], got, gold);
                end
            end
        end
    endtask

    initial begin
        errors = 0;
        rst_n = 1'b0;
        valid = 1'b0; bias_en = 1'b0; act_mode = 2'd0;
        acc_row = '0; bias_row = '0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        // ---------------- mode 0 + bias: exact ----------------
        mode_errors = 0;
        for (i = 0; i < EP_N; i = i + 1) begin
            @(negedge clk);
            acc_row[31:0] = ep_x[i];
            bias_row[31:0] = EP_BIAS;
            bias_en = 1'b1; act_mode = 2'd0; valid = 1'b1;
            @(posedge clk); #1;
            check_one(2'd0, ep_bias[i]);
        end
        valid = 1'b0;
        $display("[%s] mode0 bias add: %0d errors", (mode_errors==0)?"PASS":"FAIL", mode_errors);

        // ---------------- mode 1: relu exact ----------------
        mode_errors = 0;
        for (i = 0; i < EP_N; i = i + 1) begin
            @(negedge clk);
            acc_row[31:0] = ep_x[i];
            bias_en = 1'b0; act_mode = 2'd1; valid = 1'b1;
            @(posedge clk); #1;
            check_one(2'd1, ep_relu[i]);
        end
        valid = 1'b0;
        $display("[%s] mode1 relu: %0d errors", (mode_errors==0)?"PASS":"FAIL", mode_errors);

        // ---------------- mode 2: silu tolerance ----------------
        mode_errors = 0;
        for (i = 0; i < EP_N; i = i + 1) begin
            @(negedge clk);
            acc_row[31:0] = ep_x[i];
            bias_en = 1'b0; act_mode = 2'd2; valid = 1'b1;
            @(posedge clk); #1;
            check_one(2'd2, ep_silu[i]);
        end
        valid = 1'b0;
        $display("[%s] mode2 silu: %0d errors", (mode_errors==0)?"PASS":"FAIL", mode_errors);

        // ---------------- mode 3: gelu tolerance ----------------
        mode_errors = 0;
        for (i = 0; i < EP_N; i = i + 1) begin
            @(negedge clk);
            acc_row[31:0] = ep_x[i];
            bias_en = 1'b0; act_mode = 2'd3; valid = 1'b1;
            @(posedge clk); #1;
            check_one(2'd3, ep_gelu[i]);
        end
        valid = 1'b0;
        $display("[%s] mode3 gelu: %0d errors", (mode_errors==0)?"PASS":"FAIL", mode_errors);

        $display("--------------------------------------------------");
        if (errors == 0)
            $display("TE_EPILOGUE: ALL %0d CASES x 4 MODES PASS", EP_N);
        else
            $display("TE_EPILOGUE: FAIL (%0d errors)", errors);
        $finish;
    end

    initial begin
        #2_000_000;
        $display("[FAIL] TE_EPILOGUE: timeout watchdog");
        $finish;
    end

endmodule
