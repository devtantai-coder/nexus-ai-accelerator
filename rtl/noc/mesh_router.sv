`default_nettype none
// =============================================================================
// NEXUS NoC — 4×4 mesh router per chiplet + IO-die crossbar (spec §14)
// 2-cycle hop, 128B flit, QoS 2 classes (latency vs BW), credit flow.
// =============================================================================
module mesh_router #(
    parameter int X = 4, Y = 4,
    parameter int FLIT_W = 1024
) (
    input  wire clk, rst_n,
    // 5 ports: N,S,E,W,Local
    input  wire [4:0] in_valid,
    input  wire [FLIT_W-1:0] in_data [5],
    output logic [4:0] in_ready,
    output logic [4:0] out_valid,
    output logic [FLIT_W-1:0] out_data [5],
    input  wire [4:0] out_ready
);
    // Stub: pass-through local→local, 1-cycle
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_valid<=5'd0;
        else out_valid<=in_valid;
    end
    assign in_ready = out_ready;
    genvar i; generate for(i=0;i<5;i++) assign out_data[i]=in_data[i]; endgenerate
endmodule
