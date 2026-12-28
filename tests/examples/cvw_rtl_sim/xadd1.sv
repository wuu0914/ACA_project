///////////////////////////////////////////
// xadd1.sv
//
// Minimal custom instruction used by this CV-Wally tutorial.
///////////////////////////////////////////

module xadd1 #(parameter XLEN = 64) (
  input  logic [XLEN-1:0] A, B,
  output logic [XLEN-1:0] Result
);

  /* Xadd1 rd, rs1, rs2: rd = rs1 + rs2 + 1. */
  assign Result = A + B + 1;

endmodule
