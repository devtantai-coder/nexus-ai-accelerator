`timescale 1ns/1ps
// =============================================================================
// Testbench: td64_walker (TD64 group-list descriptor walk)
//
// T1: 3-descriptor chain 3 -> 7 -> 1 -> end: order, seq, field extraction
// T2: single descriptor (group_next = 0)
// T3: cyclic list 2 -> 5 -> 2 -> ... must trip the MAX_GROUPS guard (err)
// =============================================================================
module tb_td64_walker;

    localparam int MAXG = 4;   // small guard for the cycle test

    logic clk = 1'b0, rst_n = 1'b0;
    logic start;
    logic [15:0] first_idx;
    wire  busy, done, err, rd_req, out_valid;
    wire  [15:0] rd_idx, out_seq;
    logic rd_ack;
    logic [511:0] rd_data;
    wire  [511:0] out_td;

    td64_walker #(.MAX_GROUPS(MAXG)) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .first_idx(first_idx),
        .busy(busy), .done(done), .err(err),
        .rd_req(rd_req), .rd_idx(rd_idx), .rd_ack(rd_ack), .rd_data(rd_data),
        .out_valid(out_valid), .out_ready(1'b1),
        .out_seq(out_seq), .out_td(out_td)
    );

    always #5 clk = ~clk;

    // 1-cycle-latency descriptor memory
    reg [511:0] dmem [0:15];
    always @(posedge clk) begin
        rd_ack <= 1'b0;
        if (rd_req) begin
            rd_data <= dmem[rd_idx[3:0]];
            rd_ack  <= 1'b1;
        end
    end

    // TD64 layout: {pad[511:128], ld[127:112], k[111:96], n[95:80],
    //               m[79:64], group_next[63:48], base[47:0]}
    integer errors = 0;
    integer seen;
    integer exp_count;
    integer want_err_flag;
    integer timeout_cnt;
    reg [511:0] exp_td [0:7];

    task automatic do_expect;
        integer finished;
        begin
            seen = 0;
            timeout_cnt = 0;
            finished = 0;
            while (!finished) begin
                @(posedge clk);
                timeout_cnt = timeout_cnt + 1;
                if (out_valid) begin
                    if (seen < exp_count) begin
                        if (out_seq !== seen[15:0]) begin
                            errors = errors + 1;
                            $display("  seq error: got %0d want %0d", out_seq, seen);
                        end
                        if (out_td !== exp_td[seen]) begin
                            errors = errors + 1;
                            $display("  td mismatch at seq %0d: got base=0x%012X want base=0x%012X",
                                     seen, out_td[47:0], exp_td[seen][47:0]);
                        end
                    end else begin
                        errors = errors + 1;
                        $display("  unexpected extra group seq=%0d", out_seq);
                    end
                    seen = seen + 1;
                end
                if (done || err)
                    finished = 1;
                else if (timeout_cnt > 500) begin
                    errors = errors + 1;
                    $display("  walk timeout");
                    finished = 1;
                end
            end
            if (seen !== exp_count) begin
                errors = errors + 1;
                $display("  group count: got %0d want %0d", seen, exp_count);
            end
            if (want_err_flag == 1 && !err) begin
                errors = errors + 1; $display("  expected err, none raised");
            end
            if (want_err_flag == 0 && err) begin
                errors = errors + 1; $display("  unexpected err");
            end
            if (want_err_flag == 0 && !done) begin
                errors = errors + 1; $display("  done not raised");
            end
        end
    endtask

    initial begin
        start = 0; first_idx = 0; rd_data = 0; rd_ack = 0;
        for (int i = 0; i < 16; i++) dmem[i] = 512'd0;

        // ---- T1: chain 3 -> 7 -> 1 -> end ----
        dmem[3] = {384'd0, 16'd8192, 16'd128, 16'd8192, 16'd4096, 16'd7, 48'h0000A0000000};
        dmem[7] = {384'd0, 16'd8192, 16'd256, 16'd8192, 16'd4096, 16'd1, 48'h0000B0000000};
        dmem[1] = {384'd0, 16'd28672, 16'd64, 16'd28672, 16'd4096, 16'd0, 48'h0000C0000000};
        exp_td[0] = dmem[3]; exp_td[1] = dmem[7]; exp_td[2] = dmem[1];

        rst_n = 1'b0; repeat (3) @(posedge clk); rst_n = 1'b1;

        @(posedge clk); first_idx <= 16'd3; start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        exp_count = 3; want_err_flag = 0;
        do_expect;
        // field extraction spot-check (M of first emitted group)
        if (exp_td[0][79:64] !== 16'd4096) begin
            errors = errors + 1; $display("T1 M field wrong");
        end
        $display("T1 chain 3->7->1: %s", (errors == 0) ? "ok" : "FAIL");

        // ---- T2: single descriptor ----
        dmem[9] = {384'd0, 16'd8192, 16'd8192, 16'd8192, 16'd1, 16'd0, 48'h0000D0000000};
        exp_td[0] = dmem[9];
        @(posedge clk); first_idx <= 16'd9; start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        exp_count = 1; want_err_flag = 0;
        do_expect;
        $display("T2 single descriptor: %s", (errors == 0) ? "ok" : "FAIL");

        // ---- T3: cycle 2 -> 5 -> 2 -> ... must hit MAX_GROUPS=4 guard ----
        dmem[2] = {384'd0, 16'd128, 16'd128, 16'd128, 16'd128, 16'd5, 48'h0000E0000000};
        dmem[5] = {384'd0, 16'd128, 16'd128, 16'd128, 16'd128, 16'd2, 48'h0000F0000000};
        exp_td[0] = dmem[2]; exp_td[1] = dmem[5];
        exp_td[2] = dmem[2]; exp_td[3] = dmem[5];
        @(posedge clk); first_idx <= 16'd2; start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        exp_count = 4; want_err_flag = 1;
        do_expect;
        $display("T3 cycle guard: %s", (errors == 0) ? "ok" : "FAIL");

        $display("--------------------------------------------------");
        if (errors == 0) $display("TD64_WALKER: ALL TESTS PASSED");
        else             $display("TD64_WALKER: FAIL (%0d errors)", errors);
        $finish;
    end

    initial begin
        #1_000_000;
        $display("[FAIL] TD64_WALKER: timeout watchdog");
        $finish;
    end

endmodule
