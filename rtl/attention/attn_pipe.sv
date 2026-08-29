`default_nettype none
// =============================================================================
// NEXUS Attention Pipe — fused Q@K + online softmax + P@V (attn_pipe) spec §6
// Online rescaling of accumulator RF by alpha (softmax_online.alpha) is the
// critical path (§6 bottleneck). This stub wires softmax_online + te_array.
// =============================================================================
module attn_pipe #(
    parameter int W = 16
) (
    input  wire clk, rst_n,
    input  wire valid, first,
    input  wire [31:0] m_old, l_old,
    input  wire [W*32-1:0] s_in,
    output logic out_valid,
    output logic [31:0] m_new, l_new, alpha,
    output logic [W*32-1:0] p_out
);
    softmax_online #(.W(W)) u_sm (
        .clk(clk), .rst_n(rst_n), .valid(valid), .first(first),
        .m_old(m_old), .l_old(l_old), .s_in(s_in),
        .out_valid(out_valid), .m_new(m_new), .l_new(l_new),
        .alpha(alpha), .p_out(p_out)
    );
endmodule
