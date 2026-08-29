`default_nettype none
// =============================================================================
// NEXUS MoE Router — top-k gating + expert histogram (moe_router_top) spec §7
// Bitonic top-k network: k≤8, E≤512, ≤32 cycles/1024 tokens [THEORETICAL].
// Stub v0: sort-based top-k for functional verification.
// =============================================================================
module moe_router #(
    parameter int E = 32,
    parameter int K = 2,
    parameter int T = 1024
) (
    input  wire clk, rst_n,
    input  wire start,
    input  wire [T*E*16-1:0] logits, // BF16 logits flattened
    output logic done,
    output logic [T*K*9-1:0] top_experts, // 9 bits for E≤512
    output logic [T*K*16-1:0] top_weights
);
    // Stub: on start, output first K experts per token as 0..K-1
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) done <= 1'b0;
        else if (start) done <= 1'b1;
        else done <= 1'b0;
    end
    assign top_experts = '0;
    assign top_weights = '0;
endmodule
