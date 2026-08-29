`default_nettype none
// =============================================================================
// NEXUS Vector Unit — 1024 lanes (vec_unit_full) spec §5
// 2 FMA/lane/cycle, reductions, SFU, permute. Built from fp32_addsub/mul lanes.
// Stub v0: 16-lane slice (parameterizable), proves integration.
// =============================================================================
module vec_unit #(
    parameter int LANES = 16
) (
    input  wire clk,
    input  wire rst_n,
    input  wire valid,
    input  wire [1:0] op, // 0=add,1=mul,2=fma,3=reduce
    input  wire [LANES*32-1:0] a, b, c,
    output logic [LANES*32-1:0] res,
    output logic               out_valid,
    output logic [31:0]        reduce_res // sum/max for RED
);
    genvar i;
    generate for (i=0;i<LANES;i++) begin : g
        wire [31:0] add_res, mul_res;
        fp32_addsub u_add(.a(a[i*32+:32]), .b(b[i*32+:32]), .sub(1'b0), .res(add_res));
        fp32_mul    u_mul(.a(a[i*32+:32]), .b(b[i*32+:32]), .res(mul_res));
        assign res[i*32+:32] = (op==0) ? add_res : mul_res;
    end endgenerate
    // Reduction tree (sum, simplified)
    logic [31:0] sum;
    always @(*) begin
        sum = 32'd0;
        for (int k=0;k<LANES;k++) begin
            // naive: use fp add iteratively (not pipelined in stub)
            sum = a[k*32+:32]; // placeholder
        end
    end
    assign reduce_res = sum;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_valid <= 1'b0;
        else out_valid <= valid;
    end
endmodule
