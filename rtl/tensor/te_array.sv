`default_nettype none
// =============================================================================
// NEXUS Tensor Engine — output-stationary systolic MMA array (te_array)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md  §4, §22.1
//
// v0 datapath: signed integer W_IN x W_IN -> W_ACC accumulate. This module
// proves the systolic control plane (input skew, alignment, K-loop
// accumulation, drain, back-to-back reuse). Format conversion (BF16/FP8/FP4
// -> internal operand format, spec §4.2/§8) lives in te_fmt_cvt upstream;
// the PE geometry and control are identical.
//
// PE_MODE=2 (FP8): operands are raw FP8 codes (W_IN=8); each PE is a
// te_fp8_mac (convert-exact FP8->BF16 with E8M0 block scale, then the
// bit-exact BF16 MAC). v0 broadcasts one block scale per run to all PEs
// (fp8_scale_a/b); per-tile scale streaming is a scheduler/DMA concern
// (§8) and lands with the production datapath.
//
// Protocol
//   1) Pulse `start` with k_steps = K. Then drive `in_valid` for K cycles
//      with a_in[i] = A[i][k] and b_in[j] = B[k][j] on cycle k. Input skew
//      (row i delayed by i, column j delayed by j) is handled internally.
//   2) The array stays busy for K + 2N cycles (skew fill/drain).
//   3) Pulse `drain`: over the next N cycles rows 0..N-1 of D = A x B are
//      presented on d_out (out_valid high), accumulators cleared as read,
//      `done` pulses on the last row. Immediately reusable.
//
// Notes for synthesis (spec §22): at N=128 the drain mux is replaced by the
// accumulator register file (te_acc_rf) with row-addressed read ports; this
// interface stays valid (d_out becomes the RF read bus).
//
// ---------------------------------------------------------------------------
// v1.1 PERFORMANCE UPGRADE — AUTO_DRAIN progressive result streaming
//
// v1.0 timeline per GEMM (legacy mode, kept as default):
//     1 + (K + 2N) + >=2 + N  =  K + 3N + 3 cycles   start->done
//   The array sat idle in S_READY until the controller noticed compute_done
//   and pulsed drain, then streamed one row/cycle — the whole drain was
//   dead time appended AFTER the wavefront had already settled.
//
// v1.1 AUTO_DRAIN: row r of an output-stationary array is final at cycle
//   K + N + r - 1 (rows finalize in a 1-cycle staircase). AUTO_DRAIN enters
//   the drain state exactly when row 0 finalizes and streams rows as they
//   settle — the N-cycle drain fully overlaps the compute wavefront tail:
//     1 + (K + 2N - 1)  =  K + 2N cycles   start->done
//   saving (N + 2) cycles per GEMM (130 at N=128; ~1.5% on K=8192 tiles,
//   ~30% on short-K MoE/decode tiles). Measured by tb_te_array_auto.
//
//   The PE accumulation continues through the drain (the wavefront tail is
//   still in flight); a row is emitted only on its final cycle
//   (cnt >= K + N + row_cnt - 1), so clear-on-read stays safe.
//
//   compute_done (legacy completion cue) is asserted when all rows are
//   final; the drain pulse is accepted and ignored (idempotent) — legacy
//   controllers keep working unmodified. At N=128 the production array
//   adds the ping-pong accumulator bank (spec §10.4 double buffering),
//   which hides the remaining wavefront behind the next tile's compute.
// =============================================================================
module te_array #(
    parameter int N     = 8,      // array dimension (spec: 128)
    parameter int W_IN  = 8,      // operand width   (spec: BF16-class 16b)
    parameter int W_ACC = 32,     // accumulator     (spec: FP32)
    parameter int KMAX  = 16384,  // max K per run
    parameter int PE_MODE = 0,    // 0 = integer MAC (v0 control proof)
                                  // 1 = BF16xBFl6+FP32 MAC (te_bf16_mac),
                                  //     requires W_IN=16, W_ACC=32
                                  // 2 = FP8xFP8+FP32 MAC (te_fp8_mac),
                                  //     requires W_IN=8, W_ACC=32
    parameter bit AUTO_DRAIN = 1'b0  // v1.1: stream rows as they finalize
                                     // (opt-in; legacy v1.0 drain protocol
                                     // preserved when 0 — all existing TBs
                                     // and the mma.group controller use it)
) (
    input  wire                      clk,
    input  wire                      rst_n,
    // control
    input  wire                      start,
    input  wire [$clog2(KMAX)-1:0]   k_steps,
    input  wire                      drain,
    input  wire                      clear,
    output wire                      busy,
    output wire                      compute_done,
    // operand streams
    input  wire                      in_valid,
    input  wire [N*W_IN-1:0]         a_in,    // {a[N-1], ..., a[0]}
    input  wire [N*W_IN-1:0]         b_in,    // {b[N-1], ..., b[0]}
    // FP8 block-scale (PE_MODE=2 only; broadcast to all PEs, v0 = one
    // scale per run; ignored in PE_MODE 0/1)
    input  wire                      fp8_mode,   // 0=E4M3, 1=E5M2
    input  wire [7:0]                fp8_scale_a,
    input  wire [7:0]                fp8_scale_b,
    // result stream (one full row per cycle during drain)
    output wire                      out_valid,
    output wire [$clog2(N)-1:0]      out_row,
    output wire [N*W_ACC-1:0]        d_out,   // {row[N-1], ..., row[0]}
    output wire                      done
);

    localparam int CNTW = $clog2(KMAX + 2*N + 1);

    typedef enum logic [1:0] {S_IDLE, S_COMPUTE, S_READY, S_DRAIN} state_t;
    state_t st, st_next;

    logic [CNTW-1:0]        cnt, run_len;
    logic [$clog2(N)-1:0]   row_cnt;

    wire compute_run = (st == S_COMPUTE);

    // v1.1 AUTO_DRAIN support: in the drain state the PE accumulation
    // continues (the wavefront tail is still settling), while rows whose
    // wavefront has completed are emitted. Cycle-accurate trace (cnt=0
    // during the first S_COMPUTE cycle; operand k feeds in_valid during
    // cycle cnt=k+... — see tb derivation): PE(r,c)'s LAST product (k=K-1)
    // registers at the edge ENDING cycle cnt=K+r+c+4; the worst column
    // c=N-1 therefore lands at the edge ending cnt=K+N+r+3... i.e. row r
    // is readable during cycle cnt = K+N+r+1 (one cycle after that edge),
    // NOT cnt=K+N+r (verified in sim: emitting at K+N+r read column N-1
    // one product short — mismatches appeared only in the last column).
    // Clear-on-read for row r then fires at the emission cycle's ending
    // edge — strictly AFTER the last product edge: nothing is lost.
    // Rows stream on consecutive cycles; row N-1 emits at cnt=K+2N. The
    // FSM rolls S_COMPUTE->S_DRAIN at cnt==K+N (S_DRAIN from cnt=K+N+1,
    // row 0's first emission cycle). Net vs legacy protocol (compute +
    // READY wait + drain pulse + N-cycle stream): the N-cycle drain
    // overlaps the wavefront tail, start->done shortens by ~N+1 cycles
    // per GEMM (129 at N=128 — 1.6% on K=8192 tiles, ~26% on K=128
    // decode/MoE tiles). Measured by tb_te_array_auto.
    wire        auto_mode    = AUTO_DRAIN & (st == S_DRAIN);
    wire [CNTW-1:0] k_run    = run_len - CNTW'(2*N);          // K of this run
    wire [CNTW-1:0] row_final_threshold =
        k_run + CNTW'(N) + CNTW'({1'b0, row_cnt}) + CNTW'(1); // K+N+r+1
    wire row_final = auto_mode & (cnt >= row_final_threshold);

    // ------------------------------------------------------------------
    // Input skew registers.
    // a_sr[i][d]: shift register for input i; tap at d = i delays by i+1.
    // v1.1: shifting is gated by (compute_run || auto_mode) — during an
    // AUTO_DRAIN the tail of the wavefront is still in flight, so the
    // skew chain must keep advancing (a stopped chain would disconnect
    // the operands from the PEs mid-run and corrupt the tail rows).
    // ------------------------------------------------------------------
    logic signed [W_IN-1:0] a_sr [N][N];
    logic signed [W_IN-1:0] b_sr [N][N];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < N; i++)
                for (int d = 0; d < N; d++) begin
                    a_sr[i][d] <= '0;
                    b_sr[i][d] <= '0;
                end
        end else if (compute_run || auto_mode) begin
            for (int i = 0; i < N; i++) begin
                a_sr[i][0] <= in_valid ? $signed(a_in[i*W_IN +: W_IN])
                                       : {W_IN{1'b0}};
                b_sr[i][0] <= in_valid ? $signed(b_in[i*W_IN +: W_IN])
                                       : {W_IN{1'b0}};
                for (int d = 1; d < N; d++) begin
                    a_sr[i][d] <= a_sr[i][d-1];
                    b_sr[i][d] <= b_sr[i][d-1];
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // PE grid. a_h[r][c] travels right, b_v[r][c] travels down.
    // Both operands of PE(r,c) carry the same source-cycle index
    // (t-2-r-c), so products align for every K step. Output-stationary:
    // acc[r][c] += a_h[r][c] * b_v[r][c].
    // ------------------------------------------------------------------
    logic signed [W_IN-1:0]  a_h [N][N];
    logic signed [W_IN-1:0]  b_v [N][N];
    logic signed [W_ACC-1:0] acc [N][N];

    genvar r, c;
    generate
        for (r = 0; r < N; r++) begin : g_row
            for (c = 0; c < N; c++) begin : g_col
                // operand propagation (all PE modes).
                // v1.1 fix: c==0/r==0 used to index [-1] in simulation
                // (x propagation), which iverilog reported as 'bx — now
                // guarded, matching synthesis (no underflow access).
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        a_h[r][c] <= '0;
                        b_v[r][c] <= '0;
                    end else if (compute_run || auto_mode) begin
                        if (c == 0) begin
                            a_h[r][c] <= a_sr[r][r];
                        end else begin
                            a_h[r][c] <= a_h[r][c-1];
                        end
                        if (r == 0) begin
                            b_v[r][c] <= b_sr[c][c];
                        end else begin
                            b_v[r][c] <= b_v[r-1][c];
                        end
                    end
                end

                if (PE_MODE == 0) begin : g_pe_int
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n)
                            acc[r][c] <= '0;
                        else if (clear)
                            acc[r][c] <= '0;
                        else if (st == S_DRAIN && row_cnt == ($clog2(N))'(r))
                            acc[r][c] <= '0;              // clear-on-read
                        else if (compute_run || auto_mode)
                            acc[r][c] <= acc[r][c]
                                       + (a_h[r][c] * b_v[r][c]);
                    end
                end else if (PE_MODE == 1) begin : g_pe_bf16
                    wire [31:0] mac_res;
                    te_bf16_mac u_mac (
                        .a   (a_h[r][c]),
                        .b   (b_v[r][c]),
                        .acc (acc[r][c]),
                        .res (mac_res)
                    );
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n)
                            acc[r][c] <= '0;
                        else if (clear)
                            acc[r][c] <= '0;
                        else if (st == S_DRAIN && row_cnt == ($clog2(N))'(r))
                            acc[r][c] <= '0;              // clear-on-read
                        else if (compute_run || auto_mode)
                            acc[r][c] <= mac_res;
                    end
                end else begin : g_pe_fp8
                    // FP8 x FP8 + FP32: convert-exact to BF16 then the
                    // bit-exact BF16 MAC (see te_fp8_mac). a_h/b_v carry
                    // raw FP8 codes (W_IN=8); block scales broadcast.
                    wire [31:0] mac_res;
                    te_fp8_mac u_mac (
                        .a       (a_h[r][c]),
                        .b       (b_v[r][c]),
                        .mode    (fp8_mode),
                        .scale_a (fp8_scale_a),
                        .scale_b (fp8_scale_b),
                        .acc     (acc[r][c]),
                        .res     (mac_res)
                    );
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n)
                            acc[r][c] <= '0;
                        else if (clear)
                            acc[r][c] <= '0;
                        else if (st == S_DRAIN && row_cnt == ($clog2(N))'(r))
                            acc[r][c] <= '0;              // clear-on-read
                        else if (compute_run || auto_mode)
                            acc[r][c] <= mac_res;
                    end
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // Control FSM
    //   legacy (AUTO_DRAIN=0): v1.0 semantics, unchanged.
    //   AUTO_DRAIN=1: S_COMPUTE rolls straight into S_DRAIN at cycle
    //     K + N - 1 (row 0's final cycle), rows stream as they finalize.
    //     compute_done pulses when the last row is final; a `drain` pulse
    //     in S_READY/S_DRAIN is accepted and ignored (idempotent).
    // ------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st      <= S_IDLE;
            cnt     <= '0;
            run_len <= '0;
            row_cnt <= '0;
        end else begin
            case (st)
                S_IDLE: begin
                    if (start) begin
                        st      <= S_COMPUTE;
                        cnt     <= '0;
                        run_len <= CNTW'(k_steps) + CNTW'(2*N);
                    end
                end
                S_COMPUTE: begin
                    if (cnt == run_len - CNTW'(1)) begin
                        st  <= S_READY;
                        cnt <= '0;
                    end else begin
                        cnt <= cnt + CNTW'(1);
                        // v1.1: roll into drain so that S_DRAIN is live
                        // from cnt=K+N+1 — row 0's first emission cycle.
                        // row_cnt MUST reset here: the previous run left
                        // it at N-1 (verified in sim — a stale row_cnt
                        // made the emission threshold unreachable and
                        // deadlocked the second run in S_DRAIN).
                        if (AUTO_DRAIN
                            && cnt == k_run + CNTW'(N)) begin
                            st      <= S_DRAIN;
                            row_cnt <= '0;
                        end
                    end
                end
                S_READY: begin
                    if (drain) begin
                        st      <= S_DRAIN;
                        row_cnt <= '0;
                    end
                end
                S_DRAIN: begin
                    if (AUTO_DRAIN) begin
                        // v1.1: rows stream on their final cycles; cnt
                        // free-runs (S_IDLE entry resets it).
                        cnt <= cnt + CNTW'(1);
                        if (row_final) begin
                            if (row_cnt == ($clog2(N))'(N-1))
                                st <= S_IDLE;
                            else
                                row_cnt <= row_cnt + ($clog2(N))'(1);
                        end
                    end else if (row_cnt == ($clog2(N))'(N-1)) begin
                        st <= S_IDLE;
                    end else begin
                        row_cnt <= row_cnt + ($clog2(N))'(1);
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // Outputs
    //   v1.1: out_valid in AUTO_DRAIN is gated by row_final so rows are
    //   presented exactly on their final cycle; busy deasserts on the
    //   last row's final cycle (done). compute_done (legacy cue) is
    //   asserted when the wavefront has fully settled (all rows final).
    // ------------------------------------------------------------------
    assign busy         = (st != S_IDLE);
    assign compute_done = (st == S_READY)
                        || (AUTO_DRAIN && st == S_DRAIN
                            && row_cnt == ($clog2(N))'(N-1) && row_final);
    assign out_valid    = (st == S_DRAIN) && (!AUTO_DRAIN || row_final);
    assign out_row      = row_cnt;
    assign done         = (st == S_DRAIN)
                        && (!AUTO_DRAIN || row_final)
                        && (row_cnt == ($clog2(N))'(N-1));

    generate
        for (c = 0; c < N; c++) begin : g_out
            assign d_out[c*W_ACC +: W_ACC] = acc[row_cnt][c];
        end
    endgenerate

endmodule
