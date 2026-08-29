//===- NexusCompiler.cpp - NEXUS MLIR pipeline driver -----------*- C++ -*-===//
// NEXUS compiler — pipeline skeleton (spec §19.5/§19.6)
//
//   PyTorch/JAX -> nexus_graph -> [FuseEpilogue, MergeSwiGLU,
//                  AttentionFusion] -> nexus_tensor -> [TileAndPlace,
//                  ScheduleAsync] -> nexus_flow -> EmitTaskBinary -> NXT1
//
// STATUS: skeleton — compiles only against a real LLVM/MLIR build
// (see CMakeLists.txt). Dialect definitions: *.td in this directory.
// The tiling/dataflow/roofline cost model is already executable in pure
// Python (compiler/nexus_graph.py) and is the reference these passes call.
//===----------------------------------------------------------------------===//

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"

// Generated headers (available after tablegen in a real build):
// #include "NexusGraphDialect.h.inc"
// #include "NexusTensorDialect.h.inc"
// #include "NexusFlowDialect.h.inc"

namespace nexus {

// Pass registration points — implementations land in Passes/*.cpp, each
// calling the shared cost model (kept numerically identical to
// compiler/nexus_graph.py; see that file for the current source of truth).
void registerFuseEpiloguePass();
void registerMergeSwiGLUPass();
void registerAttentionFusionPass();
void registerTileAndPlacePass();
void registerScheduleAsyncPass();
void registerEmitTaskBinaryPass();

/// Build the full lowering pipeline in spec order.
inline void buildNexusPipeline(mlir::OpPassManager &pm) {
  // graph-level rewrites (§19.2)
  // pm.addPass(createFuseEpiloguePass());
  // pm.addPass(createMergeSwiGLUPass());
  // pm.addPass(createAttentionFusionPass());
  // tiling + placement (§19.3/§19.4)
  // pm.addPass(createTileAndPlacePass());
  // async scheduling under M1-M8 (ISA §4)
  // pm.addPass(createScheduleAsyncPass());
  // task binary emission (§9)
  // pm.addPass(createEmitTaskBinaryPass());
  (void)pm;
}

} // namespace nexus

int main(int argc, char **argv) {
  // TODO: mlir::MlirOptMain-style driver once dialects are generated.
  llvm::errs() << "nexus-mlir: skeleton driver — build against LLVM/MLIR "
                  "to enable (see compiler/mlir/README.md)\n";
  return 0;
}
