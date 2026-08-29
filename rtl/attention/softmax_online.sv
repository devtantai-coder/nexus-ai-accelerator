`default_nettype none
// =============================================================================
// NEXUS Attention datapath — online softmax tile update (softmax_online)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §6.2 (FlashAttention-2
//       recurrence), §4.3 (attention engine)
//
// Implements the FA2 running-statistics recurrence for one score-tile row
// slice of W lanes:
//     m_new = max(m_old, max(s))
//     alpha = exp(m_old - m_new)          (rescale factor for old accumulator)
//     p_j   = exp(s_j - m_new)
//     l_new = l_old * alpha + sum_j p_j
//
// Datapath: fp32 max-tree, W× fp32_addsub (s - m_new), W+1× exp_lut
// (Q1.23 fixed-point probabilities), integer sum tree, fixed->fp32
// conversion, one fp32_mul + one fp32_addsub for l_new.
// `first` marks the row's first tile (m_old/l_old ignored, alpha forced 0).
//
// v0 accuracy: probabilities carry ~2^-10 relative error from the exp LUT
// (production: §5 SFU). m_new is exact.
// =============================================================================
module softmax_online #(
    parameter int W = 16
) (
    input  wire clk,
    input  wire rst_n,
    input  wire valid,
    input  wire first,
    input  wire [31:0]     m_old,
    input  wire [31:0]     l_old,
    input  wire [W*32-1:0] s_in,
    output logic        out_valid,
    output logic [31:0] m_new,
    output logic [31:0] l_new,
    output logic [31:0] alpha,
    output logic [W*32-1:0] p_out
);

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------
    function automatic [31:0] fmax;
        input [31:0] x, y;
        begin
            if (x[31] != y[31])
                fmax = x[31] ? y : x;                  // non-negative wins
            else if (x[31])
                fmax = (x[30:0] < y[30:0]) ? x : y;    // both negative
            else
                fmax = (x[30:0] > y[30:0]) ? x : y;    // both non-negative
        end
    endfunction

    // unsigned fixed Q1.23 (value = f × 2^-23) -> fp32, RN-even, exact
    function automatic [31:0] fixed2fp32;
        input [27:0] f;
        reg found;
        reg [4:0] b;
        integer i;
        reg [7:0] biased;
        reg [23:0] kept;
        reg [27:0] dropped, half;
        begin
            fixed2fp32 = 32'd0;
            found = 0;
            b = 0;
            for (i = 27; i >= 0; i = i - 1)
                if (f[i] && !found) begin
                    b = i[4:0];
                    found = 1;
                end
            if (found) begin
                biased = b + 8'd104;                   // E = b-23, +127
                if (b >= 5'd23) begin
                    kept = f >> (b - 5'd23);
                    if (b > 5'd23) begin
                        dropped = f & ((28'd1 << (b - 5'd23)) - 28'd1);
                        half    = 28'd1 << (b - 5'd24);
                        if ((dropped > half) || ((dropped == half) && kept[0])) begin
                            if (kept == 24'hFFFFFF) begin   // rounding carry
                                kept   = 24'h800000;
                                biased = biased + 8'd1;
                            end else
                                kept = kept + 24'd1;
                        end
                    end
                end else begin
                    kept = f << (5'd23 - b);
                end
                fixed2fp32 = {1'b0, biased, kept[22:0]};
            end
        end
    endfunction

    // ------------------------------------------------------------------
    // unpack + max tree
    // ------------------------------------------------------------------
    wire [31:0] s_lane [0:W-1];
    genvar gi;
    generate
        for (gi = 0; gi < W; gi++) begin : g_unpack
            assign s_lane[gi] = s_in[gi*32 +: 32];
        end
    endgenerate

    logic [31:0] m_tile;
    always @(*) begin
        m_tile = s_lane[0];
        for (int i = 1; i < W; i++)
            m_tile = fmax(m_tile, s_lane[i]);
    end

    wire [31:0] m_new_c = first ? m_tile : fmax(m_old, m_tile);

    // ------------------------------------------------------------------
    // p_j = exp(s_j - m_new)
    // ------------------------------------------------------------------
    wire [31:0] d_lane   [0:W-1];
    wire [23:0] p_q23    [0:W-1];
    generate
        for (gi = 0; gi < W; gi++) begin : g_exp
            fp32_addsub u_sub (.a(s_lane[gi]), .b(m_new_c),
                               .sub(1'b1), .res(d_lane[gi]));
            exp_lut u_exp (.x(d_lane[gi]), .p_q23(p_q23[gi]));
        end
    endgenerate

    // alpha = exp(m_old - m_new), forced 0 on the first tile
    wire [31:0] d_alpha;
    wire [23:0] alpha_q23_raw;
    fp32_addsub u_sub_alpha (.a(m_old), .b(m_new_c),
                             .sub(1'b1), .res(d_alpha));
    exp_lut u_exp_alpha (.x(d_alpha), .p_q23(alpha_q23_raw));
    wire [23:0] alpha_q23 = first ? 24'd0 : alpha_q23_raw;

    // ------------------------------------------------------------------
    // integer sum tree + fp32 conversions
    // ------------------------------------------------------------------
    logic [27:0] sum_fixed;
    always @(*) begin
        sum_fixed = 28'd0;
        for (int i = 0; i < W; i++)
            sum_fixed = sum_fixed + {4'd0, p_q23[i]};
    end

    wire [31:0] sum_fp32   = fixed2fp32(sum_fixed);
    wire [31:0] alpha_fp32 = fixed2fp32({4'd0, alpha_q23});

    wire [31:0] p_lane_fp32 [0:W-1];
    generate
        for (gi = 0; gi < W; gi++) begin : g_pout
            assign p_lane_fp32[gi] = fixed2fp32({4'd0, p_q23[gi]});
        end
    endgenerate

    // ------------------------------------------------------------------
    // l_new = l_old * alpha + sum(p)
    // ------------------------------------------------------------------
    wire [31:0] l_scaled, l_new_c;
    fp32_mul    u_mul (.a(l_old), .b(alpha_fp32), .res(l_scaled));
    fp32_addsub u_add (.a(l_scaled), .b(sum_fp32), .sub(1'b0), .res(l_new_c));

    // ------------------------------------------------------------------
    // output register
    // ------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            m_new     <= 32'd0;
            l_new     <= 32'd0;
            alpha     <= 32'd0;
            p_out     <= '0;
        end else begin
            out_valid <= valid;
            if (valid) begin
                m_new <= m_new_c;
                l_new <= l_new_c;
                alpha <= alpha_fp32;
                for (int i = 0; i < W; i++)
                    p_out[i*32 +: 32] <= p_lane_fp32[i];
            end
        end
    end

endmodule
