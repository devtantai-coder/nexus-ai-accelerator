//===- NexusTensorOps.td - nexus.tensor dialect (tiled IR) -*- tablegen -*-===//
// NEXUS compiler — tensor dialect (spec §19.5, §4, §5)
//
// Post-tiling IR: every op is sized to the NCC scratch partition (§12),
// carries its TD64 descriptor reference (§5) and dataflow choice (§3.6).
//
// STATUS: skeleton — not yet built (requires LLVM/MLIR toolchain).
//===----------------------------------------------------------------------===//

#ifndef NEXUS_TENSOR_OPS
#define NEXUS_TENSOR_OPS

include "mlir/IR/OpBase.td"

def NexusTensor_Dialect : Dialect {
  let name = "nexus_tensor";
  let summary = "Tiled, SRAM-footprint-checked tensor ops bound to NCCs";
  let cppNamespace = "::nexus::tensor";
}

class NexusTensor_Op<string mnemonic, list<Trait> traits = []>
    : Op<NexusTensor_Dialect, mnemonic, traits>;

def Tensor_MmaOp : NexusTensor_Op<"mma"> {
  let summary = "One tiled MMA issued to a TE (mma.group semantics, ISA §6)";
  let arguments = (ins Index:$td64,          // descriptor index (§5 TD64)
                       I32Attr:$bm, I32Attr:$bn, I32Attr:$bk,
                       I32Attr:$dataflow,    // 0=output-stat 1=weight-stat
                       I32Attr:$fmt,         // 0=bf16 1=fp8e4m3 2=fp8e5m2 3=fp4
                       I32Attr:$acc_tile);   // accumulator tile id (0..63)
  let results = (outs);
}

def Tensor_SoftmaxTileOp : NexusTensor_Op<"softmax_tile"> {
  let summary = "Online-softmax tile update (FA2 recurrence, spec §6.2)";
  let arguments = (ins Index:$scores, Index:$m_old, Index:$l_old,
                       BoolAttr:$first);
  let results = (outs Index:$m_new, Index:$l_new, Index:$p, Index:$alpha);
}

def Tensor_CvtOp : NexusTensor_Op<"cvt"> {
  let summary = "Block-scaled format conversion (te_fmt_cvt, spec §8)";
  let arguments = (ins Index:$src, I32Attr:$src_fmt, I32Attr:$dst_fmt,
                       Index:$scale_e8m0);
  let results = (outs Index:$dst);
}

#endif // NEXUS_TENSOR_OPS
