`default_nettype none
// =============================================================================
// NEXUS Accumulator RF — 64 tiles × 128×128×FP32 (te_acc_rf)
// Spec §4.1: 1 MB per TE (64 tiles), 8 live at once. Replaces drain mux at N=128.
// Interface matches te_array drain path: row-addressed read ports.
// Stub v0: functional model for integration; timing matches te_array drain (1 row/cycle).
// =============================================================================
module te_acc_rf #(
    parameter int N = 128,
    parameter int W_ACC = 32,
    parameter int NUM_TILES = 64
) (
    input  wire clk,
    input  wire rst_n,
    // write port (from TE MAC array)
    input  wire               wr_en,
    input  wire [5:0]         wr_tile,
    input  wire [$clog2(N)-1:0] wr_row,
    input  wire [$clog2(N)-1:0] wr_col,
    input  wire [W_ACC-1:0]   wr_data,
    // read port (epilogue / drain)
    input  wire               rd_en,
    input  wire [5:0]         rd_tile,
    input  wire [$clog2(N)-1:0] rd_row,
    output logic [N*W_ACC-1:0] rd_data,
    output logic              rd_valid,
    // clear
    input  wire               clear,
    input  wire [5:0]         clear_tile
);
    logic [W_ACC-1:0] mem [NUM_TILES][N][N];
    always_ff @(posedge clk) begin
        if (clear) begin
            for (int c=0;c<N;c++) mem[clear_tile][rd_row][c] <= '0;
        end else if (wr_en) begin
            mem[wr_tile][wr_row][wr_col] <= wr_data;
        end
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) rd_valid <= 1'b0;
        else rd_valid <= rd_en;
    end
    always @(*) begin
        for (int c=0;c<N;c++) rd_data[c*W_ACC+:W_ACC] = mem[rd_tile][rd_row][c];
    end
endmodule
