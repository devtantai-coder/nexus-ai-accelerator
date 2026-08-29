`default_nettype none
// =============================================================================
// NEXUS L2 Cache Controller — per chiplet, 24 MB, ~16 TB/s (spec §10.1)
// Shared among 8 NCCs via mesh NoC. Hardware-managed cache for data the
// compiler cannot statically bound (gathers, embedding lookups, host buffers).
//
// Spec: §10.2 coexistence of scratchpad + caches, §10.3 NUMA home-chiplet tags
// Directory-based coherence with SLC (IO die 48 MB). MESI, 128 B lines.
// Performance: 16 TB/s aggregate → 2 TB/s per NCC port, 30-cycle latency.
//
// This v0 implements the control + tag path; data SRAM is inferred.
// =============================================================================
module l2_controller #(
    parameter int CAPACITY_MB = 24,
    parameter int LINE_BYTES = 128,
    parameter int NUM_BANKS = 16,
    parameter int ADDR_W = 48
) (
    input  wire clk,
    input  wire rst_n,

    // NCC request ports (8 per chiplet, arbitrated round-robin)
    input  wire [7:0]               ncc_req_valid,
    input  wire [ADDR_W-1:0]        ncc_req_addr [8],
    input  wire [7:0]               ncc_req_write,
    output logic [7:0]              ncc_req_ready,
    output logic [7:0]              ncc_rsp_valid,
    output logic [1023:0]           ncc_rsp_data [8],

    // SLC / HBM refill port (to IO die)
    output logic                    refill_req,
    output logic [ADDR_W-1:0]       refill_addr,
    input  wire                     refill_ready,
    input  wire                     refill_rvalid,
    input  wire [1023:0]            refill_data,

    // Coherence directory (snoop from SLC)
    input  wire                     snoop_valid,
    input  wire [ADDR_W-1:0]        snoop_addr,
    output logic                    snoop_hit,

    // Perf
    output logic [31:0]             hit_count,
    output logic [31:0]             miss_count
);

    localparam int LINES = (CAPACITY_MB * 1024 * 1024) / LINE_BYTES; // 192K
    localparam int SETS = LINES / 16; // 16-way
    localparam int TAG_W = ADDR_W - $clog2(LINE_BYTES) - $clog2(SETS);

    // Tag array (inferred)
    logic [TAG_W-1:0] tag_array [SETS][16];
    logic             valid_array [SETS][16];
    logic [1:0]       state_array [SETS][16]; // 00=I 01=S 10=E 11=M

    // Round-robin arbiter among 8 NCCs
    logic [2:0] rr_ptr;
    logic [2:0] grant;
    logic       grant_valid;

    always @(*) begin
        grant_valid = 1'b0; grant = 3'd0;
        for (int i = 0; i < 8; i++) begin
            int idx;
            idx = (rr_ptr + i) % 8;
            if (ncc_req_valid[idx] && !grant_valid) begin
                grant = idx[2:0]; grant_valid = 1'b1;
            end
        end
    end

    // Simple tag lookup (1-cycle, pipelined)
    logic [ADDR_W-1:0] grant_addr;
    assign grant_addr = ncc_req_addr[grant];
    wire [$clog2(SETS)-1:0] set_idx = grant_addr[$clog2(LINE_BYTES)+$clog2(SETS)-1:$clog2(LINE_BYTES)];
    wire [TAG_W-1:0] tag_in = grant_addr[ADDR_W-1:ADDR_W-TAG_W];

    logic hit; logic [3:0] hit_way;
    always @(*) begin
        hit = 1'b0; hit_way = 4'd0;
        for (int w = 0; w < 16; w++) begin
            if (valid_array[set_idx][w] && tag_array[set_idx][w] == tag_in) begin
                hit = 1'b1; hit_way = w[3:0];
            end
        end
    end

    assign snoop_hit = 1'b0; // TODO: snoop tag check

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rr_ptr <= 3'd0;
            hit_count <= 32'd0; miss_count <= 32'd0;
            ncc_req_ready <= 8'd0; ncc_rsp_valid <= 8'd0;
            refill_req <= 1'b0; refill_addr <= '0;
            for (int s = 0; s < SETS; s++)
                for (int w = 0; w < 16; w++) begin
                    valid_array[s][w] <= 1'b0;
                    state_array[s][w] <= 2'b00;
                end
        end else begin
            ncc_req_ready <= 8'd0; ncc_rsp_valid <= 8'd0;
            refill_req <= 1'b0;
            if (grant_valid) begin
                ncc_req_ready[grant] <= 1'b1;
                rr_ptr <= grant + 3'd1;
                if (hit) begin
                    hit_count <= hit_count + 32'd1;
                    ncc_rsp_valid[grant] <= 1'b1;
                    // data return: would read data array (omitted, returns refill_data placeholder)
                    ncc_rsp_data[grant] <= refill_data;
                end else begin
                    miss_count <= miss_count + 32'd1;
                    refill_req <= 1'b1;
                    refill_addr <= grant_addr & ~((48'd1 << $clog2(LINE_BYTES))-1);
                end
            end
            if (refill_rvalid) begin
                // Fill: pick victim way (round-robin/LRU placeholder: way 0)
                tag_array[set_idx][0] <= tag_in;
                valid_array[set_idx][0] <= 1'b1;
                state_array[set_idx][0] <= 2'b01; // S
            end
        end
    end

endmodule
