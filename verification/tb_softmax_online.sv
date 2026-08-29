`timescale 1ns/1ps
// =============================================================================
// Testbench: softmax_online (FA2 running max/sum/probabilities recurrence)
//
// m_new must be bit-exact (pure max). p/alpha/l_new compared against the
// double-precision golden with the exp-LUT tolerance budget:
// relative 2e-3 or absolute 1e-6.
// =============================================================================
module tb_softmax_online;

    localparam int W = 16;

    `include "vectors/softmax_vectors.vh"

    logic clk = 1'b0, rst_n = 1'b0;
    logic valid, first;
    logic [31:0] m_old, l_old;
    logic [W*32-1:0] s_in;
    wire  out_valid;
    wire  [31:0] m_new, l_new, alpha;
    wire  [W*32-1:0] p_out;

    softmax_online #(.W(W)) dut (
        .clk(clk), .rst_n(rst_n),
        .valid(valid), .first(first),
        .m_old(m_old), .l_old(l_old), .s_in(s_in),
        .out_valid(out_valid), .m_new(m_new), .l_new(l_new),
        .alpha(alpha), .p_out(p_out)
    );

    always #5 clk = ~clk;

    integer errors = 0;
    integer c, j;

    // tolerance check helpers (manual fp32 -> real decode; iverilog lacks
    // $bitstoshortreal)
    function automatic real fabs;
        input real x;
        fabs = (x < 0.0) ? -x : x;
    endfunction

    function automatic real f32_to_real;
        input [31:0] b;
        integer e;
        real m;
        begin
            if (b[30:23] == 8'd0)
                f32_to_real = 0.0;               // zero (subnormals N/A here)
            else begin
                e = b[30:23] - 127;
                m = 1.0 + $itor(b[22:0]) / 8388608.0;
                f32_to_real = (b[31] ? -1.0 : 1.0) * m * (2.0 ** e);
            end
        end
    endfunction

    task automatic check_close(input [31:0] got_bits, input [31:0] gold_bits,
                               input [255:0] tag);
        real got, gold, d;
        begin
            got  = f32_to_real(got_bits);
            gold = f32_to_real(gold_bits);
            d = fabs(got - gold);
            if (!(d <= 0.000001 || d <= 0.002 * fabs(gold))) begin
                errors = errors + 1;
                if (errors <= 12)
                    $display("  %0s: got %e (0x%08X) golden %e (0x%08X)",
                             tag, got, got_bits, gold, gold_bits);
            end
        end
    endtask

    reg [255:0] tag;

    initial begin
        valid = 0; first = 0; m_old = 0; l_old = 0; s_in = '0;
        rst_n = 1'b0; repeat (3) @(posedge clk); rst_n = 1'b1;

        for (c = 0; c < SV_N; c++) begin
            @(posedge clk);
            for (j = 0; j < W; j++)
                s_in[j*32 +: 32] <= sv_scores[c][j];
            m_old <= sv_m_old[c];
            l_old <= sv_l_old[c];
            first <= sv_first[c];
            valid <= 1'b1;
            @(posedge clk);
            valid <= 1'b0;

            // wait for registered output
            wait (out_valid === 1'b1);
            @(negedge clk);   // sample mid-cycle, stable

            if (m_new !== sv_m_new[c]) begin
                errors = errors + 1;
                $display("  case %0d: m_new bit mismatch got 0x%08X golden 0x%08X",
                         c, m_new, sv_m_new[c]);
            end
            $sformat(tag, "case %0d alpha", c);
            check_close(alpha, sv_alpha[c], tag);
            $sformat(tag, "case %0d l_new", c);
            check_close(l_new, sv_l_new[c], tag);
            for (j = 0; j < W; j++) begin
                $sformat(tag, "case %0d p[%0d]", c, j);
                check_close(p_out[j*32 +: 32], sv_p[c][j], tag);
            end
            @(posedge clk);
        end

        $display("--------------------------------------------------");
        if (errors == 0)
            $display("SOFTMAX_ONLINE: ALL %0d CASES PASS (m_new bit-exact, p/alpha/l within LUT tolerance)", SV_N);
        else
            $display("SOFTMAX_ONLINE: FAIL (%0d errors)", errors);
        $finish;
    end

    initial begin
        #2_000_000;
        $display("[FAIL] SOFTMAX_ONLINE: timeout watchdog");
        $finish;
    end

endmodule
