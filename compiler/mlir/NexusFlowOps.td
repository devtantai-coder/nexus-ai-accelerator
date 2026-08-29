//===- NexusFlowOps.td - nexus.flow dialect (task IR) -*- tablegen -*-===//
// NEXUS compiler — flow dialect (spec §19.5, §9 task binary)
//
// Final IR: async task graph. Each flow.executable lowers 1:1 to a task
// binary (magic "NXT1") with TD64 tables, group lists and barrier wiring
// (async groups g0-g15, barriers b0-b255 — ISA §4).
//
// STATUS: skeleton — not yet built (requires LLVM/MLIR toolchain).
//===----------------------------------------------------------------------===//

#ifndef NEXUS_FLOW_OPS
#define NEXUS_FLOW_OPS

include "mlir/IR/OpBase.td"

def NexusFlow_Dialect : Dialect {
  let name = "nexus_flow";
  let summary = "Async task graph; lowers to NEXUS task binaries (§9)";
  let cppNamespace = "::nexus::flow";
}

class NexusFlow_Op<string mnemonic, list<Trait> traits = []>
    : Op<NexusFlow_Dialect, mnemonic, traits>;

def Flow_ExecutableOp : NexusFlow_Op<"executable"> {
  let summary = "One task binary: header + TD64 tables + instruction stream";
  let arguments = (ins StrAttr:$sym_name,
                       I32Attr:$sram_footprint,   // §9 header field
                       I32Attr:$acc_tiles,
                       I32Attr:$engine_mask);
  let regions = (region AnyRegion:$body);
}

def Flow_DispatchOp : NexusFlow_Op<"dispatch"> {
  let summary = "Enqueue an executable on an async group (g0-g15)";
  let arguments = (ins FlatSymbolRefAttr:$executable,
                       I32Attr:$group,
                       Variadic<Index>:$wait_barriers,  // b0-b255
                       I32Attr:$signal_barrier);
  let results = (outs);
}

#endif // NEXUS_FLOW_OPS
