`timescale 1ns/1ps
// =============================================================================
// Integration testbench: mma.group end-to-end datapath
//   td64_walker (descriptor walk) -> controller -> te_array (execute+drain)
//
// First system-level test in the repo: a 2-TD group list (chain 1 -> 2 -> 0,
// index 0 reserved dummy) drives two full GEMM executions on the systolic
// array with zero scalar intervention — the descriptor-driven execution loop
// that one mma.group instruction launches (ISA §4, spec §7.3).
//
// TD64 fields used: base[0] selects the operand set, K = bytes 12-13
// (bits [111:96]); M=N=4 match the te_array instance.
//
// Backpressure: the walker's valid/ready stream is exercised for real —
// TD2 is emitted while the array is still busy with TD1 and must wait.
// =============================================================================
module tb_group_exec;

    localparam int N    = 4;
    localparam int W    = 8;
    localparam int K1   = 4;
    localparam int K2   = 6;
    localparam int KMAX = 16;
    localparam logic [15:0] K1_16 = K1[15:0];
    localparam logic [15:0] K2_16 = K2[15:0];

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #5 clk = ~clk;

    // ------------------------------------------------------------------
    // walker
    // ------------------------------------------------------------------
    logic        start_w;
    logic [15:0] first_idx;
    wire         w_busy, w_done, w_err, rd_req, out_valid;
    wire  [15:0] rd_idx, out_seq;
    wire  [511:0] out_td;
    logic        out_ready;
    logic        rd_ack_r;
    logic [511:0] rd_data_r;

    td64_walker #(.MAX_GROUPS(8)) dut_walk (
        .clk(clk), .rst_n(rst_n),
        .start(start_w), .first_idx(first_idx),
        .busy(w_busy), .done(w_done), .err(w_err),
        .rd_req(rd_req), .rd_idx(rd_idx),
        .rd_ack(rd_ack_r), .rd_data(rd_data_r),
        .out_valid(out_valid), .out_ready(out_ready),
        .out_seq(out_seq), .out_td(out_td)
    );

    // descriptor memory: 1-cycle latency, TD64 = one 512-bit line
    // layout: [511:128] rsvd | [127:112] ld | [111:96] K | [95:80] N
    //         [79:64] M | [63:48] group_next | [47:0] base
    reg [511:0] dmem [0:2];
    initial begin
        dmem[0] = 512'd0;                                            // dummy
        dmem[1] = {384'd0, 16'd0, K1_16, 16'd4, 16'd4, 16'd2, 48'd0};
        dmem[2] = {384'd0, 16'd0, K2_16, 16'd4, 16'd4, 16'd0, 48'd1};
    end
    always @(posedge clk) begin
        rd_ack_r  <= rd_req;
        if (rd_req) rd_data_r <= dmem[rd_idx[1:0]];
    end

    // ------------------------------------------------------------------
    // operand ROMs + golden (exact integer reference)
    // ------------------------------------------------------------------
    reg signed [7:0]  A0 [0:3][0:K1-1], B0 [0:K1-1][0:3];
    reg signed [7:0]  A1 [0:3][0:K2-1], B1 [0:K2-1][0:3];
    reg signed [31:0] gold0 [0:3][0:3], gold1 [0:3][0:3];
    integer i, j, k;
    initial begin
        for (i = 0; i < 4; i = i + 1) begin
            for (k = 0; k < K1; k = k + 1) A0[i][k] = i + k - 2;
            for (k = 0; k < K2; k = k + 1) A1[i][k] = i - k;
        end
        for (k = 0; k < K1; k = k + 1)
            for (j = 0; j < 4; j = j + 1) B0[k][j] = 2*k - j + 1;
        for (k = 0; k < K2; k = k + 1)
            for (j = 0; j < 4; j = j + 1) B1[k][j] = k + j - 3;
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                gold0[i][j] = 0;
                for (k = 0; k < K1; k = k + 1)
                    gold0[i][j] = gold0[i][j] + A0[i][k] * B0[k][j];
                gold1[i][j] = 0;
                for (k = 0; k < K2; k = k + 1)
                    gold1[i][j] = gold1[i][j] + A1[i][k] * B1[k][j];
            end
        end
    end

    // ------------------------------------------------------------------
    // tensor array
    // ------------------------------------------------------------------
    logic        a_start, a_drain, a_in_valid;
    logic [3:0]  a_k_steps;
    wire         a_busy, a_cdone, a_out_valid, a_done;
    wire  [1:0]  a_out_row;
    wire  [N*32-1:0] a_d_out;
    logic [N*W-1:0] a_a_in, a_b_in;

    te_array #(.N(N), .W_IN(W), .W_ACC(32), .KMAX(KMAX), .PE_MODE(0))
    dut_arr (
        .clk(clk), .rst_n(rst_n),
        .start(a_start), .k_steps(a_k_steps),
        .drain(a_drain), .clear(1'b0),
        .busy(a_busy), .compute_done(a_cdone),
        .in_valid(a_in_valid), .a_in(a_a_in), .b_in(a_b_in),
        .out_valid(a_out_valid), .out_row(a_out_row),
        .d_out(a_d_out), .done(a_done)
    );

    // operand mux by descriptor base bit (combinational)
    integer r, c;
    logic [3:0] k_cnt;
    logic       cur_set;
    always @(*) begin
        a_a_in = {N*W{1'b0}};
        a_b_in = {N*W{1'b0}};
        for (r = 0; r < N; r = r + 1) begin
            if (cur_set == 1'b0) a_a_in[r*W +: W] = A0[r][k_cnt[3:0]];
            else                 a_a_in[r*W +: W] = A1[r][k_cnt[3:0]];
        end
        for (c = 0; c < N; c = c + 1) begin
            if (cur_set == 1'b0) a_b_in[c*W +: W] = B0[k_cnt[3:0]][c];
            else                 a_b_in[c*W +: W] = B1[k_cnt[3:0]][c];
        end
    end

    // ------------------------------------------------------------------
    // controller FSM: walk -> launch -> feed -> drain -> collect -> next
    // ------------------------------------------------------------------
    localparam logic [3:0] S_BOOT = 4'd0, S_WAIT_TD = 4'd1,
        S_LAUNCH = 4'd2, S_FEED = 4'd3, S_WAITB = 4'd4, S_DRAIN = 4'd5,
        S_COLLECT = 4'd6, S_CHECK = 4'd7;

    logic [3:0]  cs;
    logic [511:0] td_lat;
    logic [15:0] cur_k;
    logic        fed_first;
    logic        walk_done;
    logic [2:0]  groups_done;
    logic        order_ok;
    reg signed [31:0] res0 [0:3][0:3], res1 [0:3][0:3];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) walk_done <= 1'b0;
        else if (w_done) walk_done <= 1'b1;
    end

    integer cc;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cs          <= S_BOOT;
            start_w     <= 1'b0;
            first_idx   <= 16'd1;
            out_ready   <= 1'b0;
            a_start     <= 1'b0;
            a_drain     <= 1'b0;
            a_in_valid  <= 1'b0;
            a_k_steps   <= 4'd0;
            k_cnt       <= 4'd0;
            cur_k       <= 16'd0;
            fed_first   <= 1'b0;
            cur_set     <= 1'b0;
            groups_done <= 3'd0;
            order_ok    <= 1'b1;
            td_lat      <= 512'd0;
        end else begin
            case (cs)
                S_BOOT: begin
                    start_w   <= 1'b1;
                    first_idx <= 16'd1;
                    cs        <= S_WAIT_TD;
                end

                S_WAIT_TD: begin
                    start_w   <= 1'b0;
                    out_ready <= 1'b1;
                    // proper handshake: accept only when BOTH valid and
                    // ready are high this cycle (ready is registered, so
                    // the first cycle back here has ready still low —
                    // sampling valid alone would consume a TD the walker
                    // never saw accepted, and it would re-emit forever).
                    if (out_valid && out_ready) begin
                        td_lat    <= out_td;
                        cur_set   <= out_td[0];
                        cur_k     <= out_td[111:96];
                        out_ready <= 1'b0;
                        if (out_seq !== {13'd0, groups_done}) order_ok <= 1'b0;
                        cs        <= S_LAUNCH;
                    end
                end

                S_LAUNCH: begin
                    a_start   <= 1'b1;
                    a_k_steps <= cur_k[3:0];
                    k_cnt     <= 4'd0;
                    cs        <= S_FEED;
                end

                S_FEED: begin
                    a_start    <= 1'b0;
                    a_in_valid <= 1'b1;
                    if (!fed_first) begin
                        // First feed cycle: the array entered S_COMPUTE one
                        // edge after seeing start, so hold column 0 (k_cnt=0)
                        // without advancing; it is captured on the next edge.
                        fed_first <= 1'b1;
                    end else if (k_cnt == cur_k[3:0] - 4'd1) begin
                        a_in_valid <= 1'b0;
                        fed_first  <= 1'b0;
                        cs         <= S_WAITB;
                    end else begin
                        k_cnt <= k_cnt + 4'd1;
                    end
                end

                S_WAITB: begin
                    // busy stays high through S_READY (drain-wait), so the
                    // completion cue is compute_done, not !busy.
                    if (a_cdone) begin
                        a_drain <= 1'b1;
                        cs      <= S_DRAIN;
                    end
                end

                S_DRAIN: begin
                    a_drain <= 1'b0;
                    cs      <= S_COLLECT;
                end

                S_COLLECT: begin
                    if (a_out_valid) begin
                        for (cc = 0; cc < N; cc = cc + 1) begin
                            if (cur_set == 1'b0)
                                res0[a_out_row][cc] <=
                                    $signed(a_d_out[cc*32 +: 32]);
                            else
                                res1[a_out_row][cc] <=
                                    $signed(a_d_out[cc*32 +: 32]);
                        end
                    end
                    if (a_done) begin
                        groups_done <= groups_done + 3'd1;
                        if (walk_done && (groups_done == 3'd1))
                            cs <= S_CHECK;
                        else
                            cs <= S_WAIT_TD;
                    end
                end

                S_CHECK: ;   // handled below
                default: cs <= S_BOOT;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // final check on entry to S_CHECK
    // ------------------------------------------------------------------
    logic checked;
    integer ci, cj, errs;
    always @(posedge clk) begin
        if (cs == S_CHECK && !checked) begin
            checked <= 1'b1;
            errs = 0;
            for (ci = 0; ci < 4; ci = ci + 1) begin
                for (cj = 0; cj < 4; cj = cj + 1) begin
                    if (res0[ci][cj] !== gold0[ci][cj]) begin
                        errs = errs + 1;
                        $display("  group0 C[%0d][%0d]: got %0d want %0d",
                                 ci, cj, res0[ci][cj], gold0[ci][cj]);
                    end
                    if (res1[ci][cj] !== gold1[ci][cj]) begin
                        errs = errs + 1;
                        $display("  group1 C[%0d][%0d]: got %0d want %0d",
                                 ci, cj, res1[ci][cj], gold1[ci][cj]);
                    end
                end
            end
            if (groups_done !== 3'd2) begin
                errs = errs + 1;
                $display("  groups_done=%0d want 2", groups_done);
            end
            if (!order_ok) begin
                errs = errs + 1;
                $display("  walk order violated");
            end
            if (w_err) begin
                errs = errs + 1;
                $display("  walker raised err");
            end
            $display("--------------------------------------------------");
            if (errs == 0)
                $display("GROUP_EXEC: PASS — walker drove 2-group chain through te_array, both C matrices exact");
            else
                $display("GROUP_EXEC: FAIL (%0d errors)", errs);
            $finish;
        end
    end

    initial begin
        checked = 1'b0;
        rst_n = 1'b0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
    end

    initial begin
        #200_000;
        $display("[FAIL] GROUP_EXEC: timeout (cs=%0d groups_done=%0d walk_done=%0b)",
                 cs, groups_done, walk_done);
        $finish;
    end

`ifdef DEBUG_PROBE
    always @(posedge clk) begin
        if (rd_req)
            $display("[%0t] WALKER req idx=%0d", $time, rd_idx);
        if (out_valid && out_ready)
            $display("[%0t] HANDSHAKE seq=%0d base=%0d K=%0d next=%0d",
                     $time, out_seq, out_td[0], out_td[111:96],
                     out_td[63:48]);
        if (w_done) $display("[%0t] WALKER DONE", $time);
        if (w_err)  $display("[%0t] WALKER ERR", $time);
    end
`endif

endmodule
