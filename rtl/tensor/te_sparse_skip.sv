`default_nettype none
// =============================================================================
// NEXUS Sparse Skip — 2:4 structured + block sparsity (te_sparse_skip)
// Spec §9.1: 2-bit metadata per 4 elements → 2× throughput via MAC skip.
// Block-sparse: 128×128 bitmap → empty blocks skipped entirely.
//
// v1.1 UPGRADE (was: skip = block_skip || meta==0 stub):
//   * 2:4 metadata is per-K-CLUSTER, time-multiplexed: meta_2_4 packs
//     N clusters (one per row of the operand stream), each 2 bits,
//     valid for the current group of 4 K-steps (k % 4 selects nothing —
//     the whole cluster is skipped together when its code says zero).
//   * 2-bit codes (per cluster of 4 K elements):
//       00: all 4 elements zero      → skip all 4 cycles (full 2:4 win)
//       01: sparse pair present      → skip 2 of 4 cycles (k[0], k[1])
//       10: dense                    → no skip
//       11: reserved (treated dense)
//   * skip asserts for ALL PEs of the row-lane cluster simultaneously
//     (the array skips the whole operand column — that is how a
//     systolic array skips work: it bubbles the operand feed).
//   * block_skip gates the whole tile: asserted → skip unconditionally.
//   * Feed-side use: gate `in_valid` (or the operand mux) with !skip —
//     the skipped cycles present zeros, which contribute 0 to the
//     accumulation — mathematically identical, zero energy in the MAC
//     operand path (clock-gating/operand-isolation at the PE).
//   * Skipping does NOT advance k: the walker still steps through all K
//     positions; skipped cycles are bubble cycles (fast-forward on the
//     feed side is a scheduler optimization — §9.2 cost model decides
//     when reordering K into dense/sparse phases pays).
// =============================================================================
module te_sparse_skip #(
    parameter int N = 128                       // array width (row lanes)
) (
    input  wire [N*2-1:0] meta_2_4,   // 2 bits per lane (per K-cluster)
    input  wire           block_skip, // block bitmap says empty
    input  wire [1:0]     k_phase,    // k % 4 — phase within the cluster
    output logic          skip        // suppress MAC operands this cycle
);
    // per-lane codes; the array decision is the AND-reduction of the
    // lanes' individual skip (an operand column feeds every PE in a row,
    // so a cycle is skippable only if EVERY lane's cluster says so).
    logic [N-1:0] lane_zero;          // lane cluster fully zero
    logic [N-1:0] lane_pair;          // lane cluster is a 01 sparse pair

    genvar i;
    generate
        for (i = 0; i < N; i++) begin : g_lane
            wire [1:0] code = meta_2_4[i*2 +: 2];
            assign lane_zero[i] = (code == 2'b00);
            assign lane_pair[i] = (code == 2'b01);
        end
    endgenerate

    // A 00-cluster skips all 4 phases; a 01-pair skips phases 0-1 (the
    // two guaranteed-zero slots of the 2:4 pattern after re-sort).
    logic all_zero, all_pair;
    assign all_zero = &lane_zero;
    assign all_pair = &lane_pair;

    always_comb begin
        if (block_skip)
            skip = 1'b1;
        else if (all_zero)
            skip = 1'b1;                       // full cluster skip
        else if (all_pair && (k_phase < 2'd2))
            skip = 1'b1;                       // sparse pair zeros
        else
            skip = 1'b0;
    end
endmodule
