# compiler/mlir — NEXUS MLIR compiler skeleton

Skeleton of the production compiler (spec §19.5/§19.6). **Not built in this
repo yet** — it requires an LLVM/MLIR toolchain; see `CMakeLists.txt`.

## Pipeline

```
PyTorch / JAX graph
   └─> nexus_graph dialect        (NexusGraphOps.td)
         FuseEpilogue, MergeSwiGLU, AttentionFusion      (§19.2, §6.2)
   └─> nexus_tensor dialect       (NexusTensorOps.td)
         TileAndPlace (2 MB scratch contract, §3.6 dataflow)  (§19.3/§19.4)
         ScheduleAsync (groups g0-g15, barriers b0-b255, M1-M8) (ISA §4)
   └─> nexus_flow dialect         (NexusFlowOps.td)
         EmitTaskBinary -> NXT1 task binary + TD64 group lists  (§9, §5)
```

## Files

| File | Role |
|---|---|
| `NexusGraphOps.td` | graph dialect: gemm / attention / elementwise / fused_gemm |
| `NexusTensorOps.td` | tiled dialect: mma (TD64-bound), softmax_tile, cvt |
| `NexusFlowOps.td` | task dialect: executable, dispatch (async groups/barriers) |
| `Passes.td` | the six pass declarations in pipeline order |
| `NexusCompiler.cpp` | pipeline driver skeleton |
| `CMakeLists.txt` | build against a real LLVM/MLIR tree |

## What already runs

The passes' cost model — fusion rules, tile selection under the 2 MB NCC
scratch partition, weight/output-stationary dataflow choice, roofline time
estimate — is implemented and self-tested in pure Python:

```bash
python3 compiler/nexus_graph.py --selftest
```

That file is the numerical source of truth until the C++ passes land; the
hardware contracts it targets are proven in RTL: `te_array`/`te_bf16_mac`
(MMA), `te_fmt_cvt` (block-scaled FP8), `td64_walker` (group lists),
`softmax_online` (FA2 recurrence).
