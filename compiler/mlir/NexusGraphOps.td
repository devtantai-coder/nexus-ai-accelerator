//===- NexusGraphOps.td - nexus.graph dialect (frontend IR) -*- tablegen -*-===//
// NEXUS compiler — graph-level dialect (spec §19.5)
//
// Skeleton ODS. Captures framework graphs (PyTorch/JAX import) before any
// hardware decision: one op per logical kernel, attributes carry shape and
// dtype. Fusion passes (§19.2) rewrite this dialect in place.
//
// STATUS: skeleton — not yet built (requires LLVM/MLIR toolchain).
//===----------------------------------------------------------------------===//

#ifndef NEXUS_GRAPH_OPS
#define NEXUS_GRAPH_OPS

include "mlir/IR/OpBase.td"

def NexusGraph_Dialect : Dialect {
  let name = "nexus_graph";
  let summary = "Framework-level compute graph, target of import + fusion";
  let cppNamespace = "::nexus::graph";
}

class NexusGraph_Op<string mnemonic, list<Trait> traits = []>
    : Op<NexusGraph_Dialect, mnemonic, traits>;

def Graph_GemmOp : NexusGraph_Op<"gemm"> {
  let summary = "Dense GEMM: C = A @ B (+ epilogue after fusion)";
  let arguments = (ins AnyType:$a, AnyType:$b,
                       OptionalAttr<F64Attr>:$alpha);
  let results = (outs AnyType:$c);
  // Fusion attaches: epilogue = [bias, act, residual], merged_peer (SwiGLU)
}

def Graph_AttentionOp : NexusGraph_Op<"attention"> {
  let summary = "Fused scaled dot-product attention (FlashAttention-2 class)";
  let arguments = (ins AnyType:$q, AnyType:$k, AnyType:$v,
                       AnyType:$kv_index,       // §6.3 radix/KV page table
                       DefaultValuedAttr<F64Attr, "1.0">:$scale);
  let results = (outs AnyType:$out);
}

def Graph_ElementwiseOp : NexusGraph_Op<"elementwise"> {
  let summary = "Elementwise op (act/norm/add); fusion candidate";
  let arguments = (ins Variadic<AnyType>:$inputs,
                       StrAttr:$kind);          // silu | gelu | add | rmsnorm...
  let results = (outs AnyType:$out);
}

def Graph_FusedGemOp : NexusGraph_Op<"fused_gemm"> {
  let summary = "Post-fusion GEMM with epilogue chain + optional SwiGLU peer";
  let arguments = (ins AnyType:$a, AnyType:$b, Variadic<AnyType>:$epilogue_in,
                       StrAttr:$epilogue,      // "bias+act+add", "+swiglu"
                       I32Attr:$m, I32Attr:$n, I32Attr:$k);
  let results = (outs AnyType:$c);
}

#endif // NEXUS_GRAPH_OPS
