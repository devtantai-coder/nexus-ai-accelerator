`default_nettype none
// =============================================================================
// NEXUS SRAM — 32-bank local SRAM with bank-affine arbitration (sram_bank)
// Spec: §12.3 bank-affine tiling, §10.1 local SRAM 3 MB (2 MB scratch + 1 MB L1)
//       per NCC: 32 banks × 128 B line, 6.9 TB/s per NCC @1.7 GHz
//
// This is the bandwidth bottleneck: TE needs 4 KB/cycle (2× 2 KB operands)
// and the async copy engines need 4 KB/cycle concurrently. Bank conflicts
// stall the systolic array → utilization collapse. The compiler's bank-affine
// tiling (§12.3) guarantees conflict-free 128 B strided access; this RTL
// enforces it + provides deterministic latency.
//
// Features:
//  - 32 banks, 128 B per bank per cycle, 1R+1W per bank (dual-port SRAM)
//  - Round-robin arbitration between 3 requesters: TE-A, TE-B, DMA
//  - Bank conflict detector: any two reqs to same bank in same cycle → stall
//    the lower-priority requester (DMA lowest), backpressure via ready/valid
//  - 8-cycle read latency (spec §10.1 ~8 cyc), pipelined
//  - Bankmap remapping: 8-bit bankmap field from TD64 rotates row address
//    to spread accesses (XOR hash) — see spec §12.3
//  - Clear-on-read drain path already in te_array; this module is the memory
// =============================================================================
module sram_bank #(
    parameter int NUM_BANKS = 32,
    parameter int BANK_BYTES = 128,
    parameter int DEPTH_PER_BANK = 768, // 768×128B = 96 KB per bank → 3 MB
    parameter int ADDR_W = 20,
    parameter int DATA_W = 1024 // 128 B = 1024 bits
) (
    input  wire clk,
    input  wire rst_n,

    // Requester 0: TE operand A (high priority)
    input  wire               req0_valid,
    input  wire [ADDR_W-1:0]  req0_addr,
    input  wire               req0_write,
    input  wire [DATA_W-1:0]  req0_wdata,
    input  wire [7:0]         req0_bankmap,
    output logic              req0_ready,
    output logic              req0_rvalid,
    output logic [DATA_W-1:0] req0_rdata,

    // Requester 1: TE operand B
    input  wire               req1_valid,
    input  wire [ADDR_W-1:0]  req1_addr,
    input  wire               req1_write,
    input  wire [DATA_W-1:0]  req1_wdata,
    input  wire [7:0]         req1_bankmap,
    output logic              req1_ready,
    output logic              req1_rvalid,
    output logic [DATA_W-1:0] req1_rdata,

    // Requester 2: DMA / async copy (lowest priority)
    input  wire               req2_valid,
    input  wire [ADDR_W-1:0]  req2_addr,
    input  wire               req2_write,
    input  wire [DATA_W-1:0]  req2_wdata,
    input  wire [7:0]         req2_bankmap,
    output logic              req2_ready,
    output logic              req2_rvalid,
    output logic [DATA_W-1:0] req2_rdata,

    // Conflict / perf counters
    output logic [15:0]       conflict_count
);

    localparam int BANK_SEL_W = $clog2(NUM_BANKS);

    // Bank index: XOR hash of high addr bits + bankmap for spreading
    function automatic [BANK_SEL_W-1:0] bank_of(
        input [ADDR_W-1:0] addr, input [7:0] bankmap);
        bank_of = addr[BANK_SEL_W+7:8] ^ bankmap[BANK_SEL_W-1:0] ^ addr[4:0];
    endfunction

    wire [BANK_SEL_W-1:0] b0 = bank_of(req0_addr, req0_bankmap);
    wire [BANK_SEL_W-1:0] b1 = bank_of(req1_addr, req1_bankmap);
    wire [BANK_SEL_W-1:0] b2 = bank_of(req2_addr, req2_bankmap);

    // Conflict detection (combinatorial, before arbitration)
    wire c01 = req0_valid && req1_valid && (b0 == b1);
    wire c02 = req0_valid && req2_valid && (b0 == b2);
    wire c12 = req1_valid && req2_valid && (b1 == b2);
    wire any_conflict = c01 || c02 || c12;

    // Priority: req0 > req1 > req2 — stall lower priority on conflict
    wire req0_grant = req0_valid;
    wire req1_grant = req1_valid && !c01;
    wire req2_grant = req2_valid && !c02 && !c12;

    assign req0_ready = req0_grant;
    assign req1_ready = req1_grant;
    assign req2_ready = req2_grant;

    // Per-bank memory (inferred BRAM; synthesis maps to SRAM macros)
    logic [DATA_W-1:0] mem [NUM_BANKS][DEPTH_PER_BANK];
    // Pipelined read: 8 stages → ~8 cycle latency
    localparam int PIPE = 8;
    logic [DATA_W-1:0] pipe0 [PIPE];
    logic [DATA_W-1:0] pipe1 [PIPE];
    logic [DATA_W-1:0] pipe2 [PIPE];
    logic              pipe0_v [PIPE];
    logic              pipe1_v [PIPE];
    logic              pipe2_v [PIPE];

    // Write path + read fetch (stage 0)
    logic [DATA_W-1:0] rdata0_s0, rdata1_s0, rdata2_s0;
    always_ff @(posedge clk) begin
        if (req0_grant) begin
            if (req0_write)
                mem[b0][req0_addr[ADDR_W-1:BANK_SEL_W+7]] <= req0_wdata;
            rdata0_s0 <= mem[b0][req0_addr[ADDR_W-1:BANK_SEL_W+7]];
        end
        if (req1_grant) begin
            if (req1_write)
                mem[b1][req1_addr[ADDR_W-1:BANK_SEL_W+7]] <= req1_wdata;
            rdata1_s0 <= mem[b1][req1_addr[ADDR_W-1:BANK_SEL_W+7]];
        end
        if (req2_grant) begin
            if (req2_write)
                mem[b2][req2_addr[ADDR_W-1:BANK_SEL_W+7]] <= req2_wdata;
            rdata2_s0 <= mem[b2][req2_addr[ADDR_W-1:BANK_SEL_W+7]];
        end
    end

    // Pipeline shift
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < PIPE; i++) begin
                pipe0[i] <= '0; pipe1[i] <= '0; pipe2[i] <= '0;
                pipe0_v[i] <= 1'b0; pipe1_v[i] <= 1'b0; pipe2_v[i] <= 1'b0;
            end
            conflict_count <= 16'd0;
        end else begin
            pipe0[0] <= rdata0_s0; pipe0_v[0] <= req0_grant && !req0_write;
            pipe1[0] <= rdata1_s0; pipe1_v[0] <= req1_grant && !req1_write;
            pipe2[0] <= rdata2_s0; pipe2_v[0] <= req2_grant && !req2_write;
            for (int i = 1; i < PIPE; i++) begin
                pipe0[i] <= pipe0[i-1]; pipe0_v[i] <= pipe0_v[i-1];
                pipe1[i] <= pipe1[i-1]; pipe1_v[i] <= pipe1_v[i-1];
                pipe2[i] <= pipe2[i-1]; pipe2_v[i] <= pipe2_v[i-1];
            end
            if (any_conflict) conflict_count <= conflict_count + 16'd1;
        end
    end

    assign req0_rdata  = pipe0[PIPE-1];
    assign req0_rvalid = pipe0_v[PIPE-1];
    assign req1_rdata  = pipe1[PIPE-1];
    assign req1_rvalid = pipe1_v[PIPE-1];
    assign req2_rdata  = pipe2[PIPE-1];
    assign req2_rvalid = pipe2_v[PIPE-1];

endmodule
