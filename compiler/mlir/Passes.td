//===- Passes.td - NEXUS compiler pass declarations -*- tablegen -*-===//
// NEXUS compiler — pass pipeline (spec §19.2-19.6)
//
// STATUS: skeleton — not yet built (requires LLVM/MLIR toolchain).
// The executable cost model for tiling/dataflow/roofline decisions already
// exists in pure Python: compiler/nexus_graph.py (selftest passing).
//===----------------------------------------------------------------------===//

#ifndef NEXUS_PASSES
#define NEXUS_PASSES

include "mlir/Pass/PassBase.td"

def FuseEpiloguePass : Pass<"nexus-fuse-epilogue", "ModuleOp"> {
  let summary = "GEMM + bias/act/residual -> fused epilogue (§19.2 rule 1-3)";
}

def MergeSwiGLUPass : Pass<"nexus-merge-swiglu", "ModuleOp"> {
  let summary = "Merge gate/up GEMMs sharing an operand (§19.2 rule 4)";
}

def TileAndPlacePass : Pass<"nexus-tile-place", "ModuleOp"> {
  let summary = "Choose (BM,BN,BK) under the 2MB scratch contract, pick "
                "dataflow by shape (§19.3/§19.4/§3.6); cost model: "
                "compiler/nexus_graph.py";
}

def AttentionFusionPass : Pass<"nexus-attention-fusion", "ModuleOp"> {
  let summary = "QKV merge + FA2 tiling with online softmax (§6.2); "
                "datapath proven in rtl/attention/softmax_online.sv";
}

def ScheduleAsyncPass : Pass<"nexus-schedule-async", "ModuleOp"> {
  let summary = "Assign async groups g0-g15 and barriers b0-b255 under "
                "memory-model rules M1-M8 (ISA §4)";
}

def EmitTaskBinaryPass : Pass<"nexus-emit-task", "ModuleOp"> {
  let summary = "Serialize flow.executable -> NXT1 task binary (§9) with "
                "TD64 group lists for td64_walker (rtl/moe/td64_walker.sv)";
}

#endif // NEXUS_PASSES
