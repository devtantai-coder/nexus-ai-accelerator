`default_nettype none
// =============================================================================
// NEXUS Descriptor Engine — TD64 group-list walker (td64_walker)
// Spec: docs/NEXUS_Architecture_Specification_v1.0.md §5 (TD64), §7 (MoE),
//       isa/nexus_isa_v1.md §5 (TD64 byte layout, normative)
//
// Walks a null-terminated linked list of TD64 descriptors starting at
// first_idx: fetches each 512-bit descriptor through a simple req/ack read
// port, emits it on the group stream (out_valid/out_seq/out_td), and follows
// group_next (TD64 bytes 6-7 = bits [63:48]) until it is zero.
//
// This is the hardware path that lets one mma.group instruction launch an
// entire expert list (MoE) or a multi-tile GEMM chain with zero scalar
// intervention (§7.3 expert-walk latency budget).
//
// ---------------------------------------------------------------------------
// v1.1 PERFORMANCE UPGRADE — overlapped pointer chase (2 cycles/group)
//
// v1.0 walked one descriptor every 5-6 cycles:
//     S_REQ -> S_WAIT -> S_EMIT -> S_NEXT -> S_REQ ...   (all registered)
// A 256-group mma.group chain therefore spent >1200 cycles in pure launch
// overhead — directly against the §7.3 budget (walk hidden under the first
// group's compute).
//
// v1.1 overlaps fetch and emit. group_next of the descriptor being captured
// is known at capture time, so the successor fetch is issued in the SAME
// cycle the current descriptor starts emitting:
//
//     edge 0 : start -> req(TD0)
//     edge 2 : ack(TD0) -> emit TD0, req(TD1)      [overlapped]
//     edge 3 : TD0 accepted
//     edge 4 : ack(TD1) -> emit TD1, req(TD2)      [overlapped]
//     ...
//
// Steady state: 2 cycles per descriptor — the minimum a registered-ack
// 1-cycle memory allows (the next index only exists inside the current
// descriptor, so at least one memory round-trip must serialize per step;
// everything else is hidden). ~2.5-3x faster walk than v1.0.
//
// Consumer stall (out_ready low): the in-flight prefetch parks in
// (pend_td, pend_v) and is handed over with ZERO bubbles once the stalled
// descriptor is finally accepted.
//
// Interface contract preserved: out_valid holds until out_ready, walk order
// and seq numbering unchanged, done/err are 1-cycle pulses.
//
// Guard rails (same semantics as v1.0): a chain that would exceed
// MAX_GROUPS descriptors (this also catches list cycles — a cycle is an
// unbounded chain) emits exactly MAX_GROUPS descriptors then raises err.
// =============================================================================
module td64_walker #(
    parameter int MAX_GROUPS = 256
) (
    input  wire         clk,
    input  wire         rst_n,

    // command
    input  wire         start,
    input  wire [15:0]  first_idx,     // index of first TD64
    output logic        busy,
    output logic        done,          // 1-cycle pulse, walk complete
    output logic        err,           // 1-cycle pulse, chain too long / cycle

    // descriptor memory read port (registered ack, 1-cycle data latency)
    output logic        rd_req,        // 1-cycle pulse
    output logic [15:0] rd_idx,
    input  wire         rd_ack,
    input  wire [511:0] rd_data,

    // group output stream — valid/ready handshake: out_valid holds high
    // until the consumer asserts out_ready (the TE may be busy draining
    // the previous group; a bare pulse would be lost). Descriptors leave
    // in walk order.
    output logic        out_valid,
    input  wire         out_ready,
    output logic [15:0] out_seq,       // 0-based position in the walk
    output logic [511:0] out_td
);

    typedef enum logic [1:0] {S_IDLE, S_RUN, S_DONE, S_ERR} state_e;
    state_e st;

    // current descriptor (registered; drives the emit mux)
    logic [511:0] td_q;
    logic [15:0]  seq;                 // seq of the descriptor being emitted
    // parked prefetch (arrived while the live descriptor waited on out_ready)
    logic [511:0] pend_td;
    logic         pend_v;

    wire [15:0] group_next = td_q[63:48];
    wire        accepted   = out_valid && out_ready;

    // ------------------------------------------------------------------
    // Fetch issue helper: speculative fetch of the successor of a TD we
    // are capturing this edge (idx = its group_next), if the chain
    // continues and the guard has room for one more group.
    // ------------------------------------------------------------------
    function automatic logic fetch_ok;
        input logic [511:0] td;        // descriptor being captured
        input logic [15:0]  next_seq;  // seq the successor would carry
        begin
            fetch_ok = (td[63:48] != 16'd0)
                    && (next_seq < MAX_GROUPS[15:0]);
        end
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st        <= S_IDLE;
            busy      <= 1'b0;
            done      <= 1'b0;
            err       <= 1'b0;
            rd_req    <= 1'b0;
            rd_idx    <= 16'd0;
            out_valid <= 1'b0;
            out_seq   <= 16'd0;
            out_td    <= 512'd0;
            td_q      <= 512'd0;
            pend_td   <= 512'd0;
            pend_v    <= 1'b0;
            seq       <= 16'd0;
        end else begin
            // defaults: pulses go low unless re-asserted below
            done   <= 1'b0;
            err    <= 1'b0;
            rd_req <= 1'b0;

            case (st)
                // ------------------------------------------------------
                S_IDLE: begin
                    busy      <= 1'b0;
                    out_valid <= 1'b0;
                    if (start) begin
                        rd_req <= 1'b1;
                        rd_idx <= first_idx;
                        seq    <= 16'd0;
                        busy   <= 1'b1;
                        pend_v <= 1'b0;
                        st     <= S_RUN;
                    end
                end

                // ------------------------------------------------------
                // Active walk: capture/emit overlapped pointer chase.
                // ------------------------------------------------------
                S_RUN: begin
                    if (accepted) begin
                        // live descriptor consumed this edge
                        if (group_next == 16'd0) begin
                            st        <= S_DONE;              // chain end
                            out_valid <= 1'b0;
                        end else if (seq + 16'd1 >= MAX_GROUPS[15:0]) begin
                            st        <= S_ERR;               // chain guard
                            out_valid <= 1'b0;
                        end else if (pend_v) begin
                            // parked descriptor -> current, zero bubbles;
                            // prefetch its successor in the same edge
                            td_q      <= pend_td;
                            seq       <= seq + 16'd1;
                            out_seq   <= seq + 16'd1;
                            out_td    <= pend_td;
                            out_valid <= 1'b1;
                            pend_v    <= 1'b0;
                            if (fetch_ok(pend_td, seq + 16'd2)) begin
                                rd_req <= 1'b1;
                                rd_idx <= pend_td[63:48];
                            end
                        end else if (rd_ack) begin
                            // successor ack landed exactly as the current
                            // descriptor was accepted: becomes current
                            td_q      <= rd_data;
                            seq       <= seq + 16'd1;
                            out_seq   <= seq + 16'd1;
                            out_td    <= rd_data;
                            out_valid <= 1'b1;
                            if (fetch_ok(rd_data, seq + 16'd2)) begin
                                rd_req <= 1'b1;
                                rd_idx <= rd_data[63:48];
                            end
                        end else begin
                            // successor fetch already in flight; its ack
                            // will set up the next emission
                            seq       <= seq + 16'd1;
                            out_valid <= 1'b0;
                        end
                    end else if (out_valid) begin
                        // stalled on the consumer: park the prefetch ack
                        // (issued during the previous emission) so the
                        // handover later is bubble-free
                        if (rd_ack) begin
                            pend_td <= rd_data;
                            pend_v  <= 1'b1;
                        end
                    end else begin
                        // idle emission window: a capture ack starts the
                        // next emission and speculatively fetches the
                        // successor in the same edge
                        if (rd_ack) begin
                            td_q      <= rd_data;
                            out_seq   <= seq;
                            out_td    <= rd_data;
                            out_valid <= 1'b1;
                            if (fetch_ok(rd_data, seq + 16'd1)) begin
                                rd_req <= 1'b1;
                                rd_idx <= rd_data[63:48];
                            end
                        end
                    end
                end

                // ------------------------------------------------------
                S_DONE: begin
                    done <= 1'b1;
                    busy <= 1'b0;
                    st   <= S_IDLE;
                end

                // ------------------------------------------------------
                S_ERR: begin
                    err  <= 1'b1;
                    busy <= 1'b0;
                    st   <= S_IDLE;
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
