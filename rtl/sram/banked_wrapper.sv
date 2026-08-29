`default_nettype none
module banked_sram_wrapper #(parameter BANKS=32) (input clk, rst_n, input valid, output ready); assign ready=valid; endmodule
