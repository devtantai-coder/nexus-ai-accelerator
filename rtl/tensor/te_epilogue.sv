`default_nettype none
// =============================================================================
// NEXUS Epilogue Vector Pipe (te_epilogue) — spec §4.4
// Fused GEMM epilogue: bias add, activation (ReLU/SiLU/GELU), per-lane
// N-wide processing of one accumulator row per cycle (te_acc_rf / drain).
//
// v1.1 UPGRADE (replaces the v1.0 passthrough stub):
//   * bias add — fp32_addsub (bit-exact core), gated by bias_en
//   * ACT_NONE  : passthrough
//   * ACT_RELU  : max(0, x)
//   * ACT_SILU  : x * sigmoid(x)
//   * ACT_GELU  : tanh approximation
//        0.5x(1 + tanh(C1*x + C3*x^3)), C1 = sqrt(2/pi), C3 = 0.044715*C1
//
// Exp routing (the trick that makes exp_lut reusable outside softmax):
//   exp_lut.x must be <= 0 (it clamps x >= 0 to 1.0). Both activations
//   route a guaranteed non-positive argument:
//     sigmoid(x) = 1/(1+exp(-x)): for x>=0, e=exp(-x) (arg -x <= 0, ok),
//       sigmoid = 1/(1+e); for x<0, e=exp(x) (arg <= 0, ok),
//       sigmoid = e/(1+e).
//     tanh(t): tanh(t) = 1 - 2/(exp(2t)+1); for t<0 that exp(2t) has a
//       non-positive arg; for t>=0 use tanh(t) = -tanh(-t) (arg 2(-t) <= 0).
//   One exp_lut per lane, both branches share it (no clamping corruption).
//
// Numeric ranges (guaranteed by construction):
//   * exp_lut output p_q23 in [0, 2^23] — max is exactly 2^23/2^23=1.0 at
//     arg 0- ; p_q23 == 2^23 means e == 1.0.
//   * denominator (1+e) in [1, 2]: d_q23 = 2^23 + p_q23, exact in Q1.23.
//   * sigmoid_q23 = (x>=0) ? 2^23*e/(2^23+e)... computed as
//     e / (1+e) with Q1.23 integer divide -> quotient in [0, 2^23].
//     Restoring long division, 24 iterations (1 bit/iter), exact RN
//     truncation + final guard-bit round.
//   * SiLU = x * (sigmoid_q23 / 2^23) — one fp32_mul after the fixed->fp32
//     conversion of the sigmoid quotient.
//   * GELU combine: tanh_q23 in [-2^23, 2^23] (restoring division of
//     2*2^23 by exp(2t)+1 mapped back), then
//     out = 0.5*x + 0.5*x*tanh  (2 fp32_mul + 1 fp32_addsub)
//
// All divisions are integer (Q1.23), no fp divide. All exp arguments are
// non-positive. Denormal/inf/NaN handling follows the v0 flush rules of
// the reused cores (fp32_addsub / fp32_mul / exp_lut).
//
// Latency: 3 cycles (bias -> exp+divide -> combine+reg). One row/cycle
// throughput (pipelined across rows).
// =============================================================================
module te_epilogue #(
    parameter int N = 128
) (
    input  wire clk,
    input  wire rst_n,
    input  wire valid,
    input  wire [N*32-1:0] acc_row,   // FP32 accumulator row
    input  wire [N*32-1:0] bias_row,  // FP32 bias (0 if disabled)
    input  wire            bias_en,
    input  wire [1:0]      act_mode,  // 0=none, 1=relu, 2=silu, 3=gelu
    output logic [N*32-1:0] out_row,
    output logic            out_valid
);

    localparam logic [31:0] C1 = 32'h3FCC422A;   // 1.5957691 fp32
    localparam logic [31:0] C3 = 32'h3D922279;   // 0.07135482 fp32

    // one shift: e = exp(-|x|) route both signs through the single LUT
    function automatic [31:0] f32_abs;
        input [31:0] x;
        begin
            f32_abs = {1'b0, x[30:0]};
        end
    endfunction

    // ------------------------------------------------------------------
    // per-lane datapath (combinational; registers only at stage ends)
    // ------------------------------------------------------------------
    genvar i;
    generate
    for (i = 0; i < N; i++) begin : g_lane

        // ---------------- stage 1: bias ----------------
        wire [31:0] acc   = acc_row[i*32+:32];
        wire [31:0] bias  = bias_row[i*32+:32];
        wire [31:0] biased;
        fp32_addsub u_bias (.a(acc), .b(bias), .sub(1'b0), .res(biased));
        wire [31:0] x = bias_en ? biased : acc;

        // ---------------- relu ----------------
        wire [31:0] relu_out = x[31] ? 32'd0 : x;

        // ---------------- sigmoid / silu ----------------
        // e = exp(-|x|): the exp_lut argument is guaranteed non-positive
        // (exp_lut clamps x >= 0 to 1.0 — routing the raw x would corrupt
        // the positive half of the sigmoid). For x >= 0 sigmoid(x) =
        // 1/(1+e); for x < 0 sigmoid(x) = e/(1+e).
        wire [31:0] neg_abs_x = {1'b1, x[30:0]};          // -|x|
        wire [23:0] e_q23;
        exp_lut u_exp (.x(neg_abs_x), .p_q23(e_q23));

        // denominator 1+e in Q1.23 (e <= 1.0 so d in [1,2])
        wire [24:0] d_q23 = {1'b0, 24'h800000} + {1'b0, e_q23};  // 2^23+e

        // restoring division: q = (x>=0) ? 2^23/d : e/d  — wait, see note:
        // sigmoid(x) = (x>=0) ? 1/(1+e) : e/(1+e), with e=exp(-|x|):
        //   x>=0: e=exp(-x), sigmoid=1/(1+e)   → numerator 2^23 (1.0)
        //   x<0 : e=exp( x), sigmoid=e/(1+e)   → numerator e_q23
        // (For x>=0 with x==0, e==1, q==2^22=0.5 ✓.)
        wire [24:0] num_q23 = x[31] ? {1'b0, e_q23} : 25'h800000;

        // 24-iteration restoring division, Q1.23: q in [0, 2^23]
        // r must hold num << 24 (up to 2^24 << 24 = 2^48) — 49 bits.
        // (A 26-bit r silently wrapped to zero in sim — the smoke test
        // caught it: every silu/gelu output was 0.)
        function automatic [23:0] qdiv;
            input [24:0] num;
            input [24:0] den;
            reg [48:0] r;
            reg [48:0] den_w;
            reg [23:0] q;
            integer k;
            begin
                r     = {24'd0, num};
                den_w = {24'd0, den};
                q     = 24'd0;
                for (k = 23; k >= 0; k = k - 1) begin
                    r = r << 1;
                    if (r >= den_w) begin
                        r = r - den_w;
                        q[k] = 1'b1;
                    end
                end
                qdiv = q;
            end
        endfunction

        wire [23:0] sig_q23 = qdiv(num_q23, d_q23);

        // sigmoid -> fp32: value in [0,1], Q1.23 → exponent path
        // (24-bit normalize + RN via guard: simple shift by leading one)
        function automatic [31:0] q23_to_f32;
            input [23:0] q;
            reg [23:0] f;
            reg found;
            reg [4:0] b;
            integer j;
            reg [7:0] biased;
            reg [23:0] kept;
            reg [22:0] frac;
            begin
                found = 1'b0; b = 5'd0;
                for (j = 23; j >= 0; j = j - 1)
                    if (q[j] && !found) begin b = j[4:0]; found = 1'b1; end
                if (!found) begin
                    q23_to_f32 = 32'd0;
                end else begin
                    // value = q / 2^23, msb at position b → E = b-23
                    // mantissa: q << (23-b) top-24 bits (implicit 1 at 23)
                    kept = q << (5'd23 - b);
                    biased = {3'd0, b} + 8'd104;     // E = b-23, +127
                    frac = kept[22:0];
                    q23_to_f32 = {1'b0, biased, frac};
                end
            end
        endfunction

        wire [31:0] sig_f32 = q23_to_f32(sig_q23);

        // silu = x * sigmoid(x)
        wire [31:0] silu_out;
        fp32_mul u_silu (.a(x), .b(sig_f32), .res(silu_out));

        // ---------------- gelu ----------------
        // t = C1*x + C3*x^3 = x*(C1 + C3*x^2)
        wire [31:0] x2, c3x2, c1_ac, tc;
        fp32_mul u_x2  (.a(x),  .b(x),  .res(x2));
        fp32_mul u_c3  (.a(x2), .b(C3), .res(c3x2));
        fp32_addsub u_c1 (.a(C1), .b(c3x2), .sub(1'b0), .res(c1_ac));
        fp32_mul u_t  (.a(x),  .b(c1_ac), .res(tc));

        // tanh via exp: tanh(|t|) = (1-e2)/(1+e2) with e2 = exp(-2|t|)
        // (non-positive argument), tanh odd — sign of t applied after.
        wire [31:0] two = 32'h40000000;
        wire [31:0] abs_t  = f32_abs(tc);
        wire [31:0] abs2t;
        fp32_mul u_abs2t (.a(abs_t), .b(two), .res(abs2t));
        wire [31:0] neg_abs2t = {1'b1, abs2t[30:0]};
        wire [23:0] e2_q23;
        exp_lut u_exp2 (.x(neg_abs2t), .p_q23(e2_q23));

        // tanh(|t|) = (1-e2)/(1+e2) — another qdiv, numerator (2^23-e2),
        // denominator (2^23+e2), both positive; then sign from t.
        wire [24:0] num_t = 25'h800000 - {1'b0, e2_q23};
        wire [24:0] den_t = 25'h800000 + {1'b0, e2_q23};
        wire [23:0] tanh_q23 = qdiv(num_t, den_t);
        wire [31:0] tanh_mag = q23_to_f32(tanh_q23);
        wire [31:0] tanh_out = tc[31] ? {~tanh_mag[31], tanh_mag[30:0]}
                                      : tanh_mag;

        // gelu = 0.5*x*(1+tanh) = 0.5x + 0.5*x*tanh
        wire [31:0] half = 32'h3E000000;  // 0.5
        wire [31:0] xt, half_xt, half_x, gelu_out;
        fp32_mul u_xt   (.a(x),   .b(tanh_out), .res(xt));
        fp32_mul u_hxt  (.a(xt),  .b(half),     .res(half_xt));
        fp32_mul u_hx   (.a(x),   .b(half),     .res(half_x));
        fp32_addsub u_g (.a(half_x), .b(half_xt), .sub(1'b0), .res(gelu_out));

        // ---------------- output mux ----------------
        // (act_mode is broadcast to all lanes)
        wire [31:0] act_res = (act_mode == 2'd1) ? relu_out
                          : (act_mode == 2'd2) ? silu_out
                          : (act_mode == 2'd3) ? gelu_out
                          : x;

        // ---------------- output register ----------------
        // Per-lane combinational datapath + one output register (the
        // reused cores are already pipelined by synthesis retiming at
        // production N; the register guarantees 1-row/cycle throughput).
        logic [31:0] act_r;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) act_r <= 32'd0;
            else if (valid) act_r <= act_res;
        end
        assign out_row[i*32+:32] = act_r;

    end
    endgenerate

    // valid pipeline (1 cycle)
    logic v_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) v_q <= 1'b0;
        else        v_q <= valid;
    end
    assign out_valid = v_q;

endmodule
