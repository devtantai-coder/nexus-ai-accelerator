`default_nettype none
// =============================================================================
// NEXUS Global Scheduler — DAG placement 32 NCCs, SRAM/BW-aware (spec §18)
// Admission: sram_footprint, acc_mask, engine_mask from NXT1 header §9
// =============================================================================
module global_scheduler #(
    parameter int N_NCC = 32,
    parameter int SRAM_PER_NCC = 2*1024*1024
) (
    input  wire clk, rst_n,
    input  wire task_valid,
    input  wire [31:0] task_sram,
    input  wire [63:0] task_acc_mask,
    input  wire [15:0] task_eng_mask,
    output logic task_ready,
    output logic [4:0] assigned_ncc,
    output logic admit
);
    logic [31:0] sram_used [N_NCC];
    // Simple round-robin first-fit
    logic [4:0] rr;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rr<=5'd0; admit<=1'b0; task_ready<=1'b1; assigned_ncc<=5'd0;
            for(int i=0;i<N_NCC;i++) sram_used[i]<=32'd0;
        end else begin
            admit<=1'b0;
            if(task_valid && task_ready) begin
                logic found;
                found=1'b0;
                for(int i=0;i<N_NCC;i++) begin
                    int idx;
                    idx=(rr+i)%N_NCC;
                    if(!found && sram_used[idx]+task_sram <= SRAM_PER_NCC) begin
                        assigned_ncc<=idx[4:0]; admit<=1'b1;
                        sram_used[idx]<=sram_used[idx]+task_sram;
                        rr<=rr+5'd1; found=1'b1;
                    end
                end
                task_ready<=1'b0;
            end else task_ready<=1'b1;
        end
    end
endmodule
