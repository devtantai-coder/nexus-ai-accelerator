# NEXUS Compiler

Target stack (spec §19): LLVM/MLIR with `nexus.graph` → `nexus.tensor` →
`nexus.flow` dialects, emitting NEXUS ISA task binaries (§17, `isa/nexus_isa_v1.md`).

## Current status

| Component | Location | Status |
|---|---|---|
| Mini graph compiler (T0 cost model) | `nexus_graph.py` | **running — selftest ALL PASS** |
| MLIR dialects + passes | `mlir/` (ODS `.td` skeletons + pipeline driver + CMake) | skeleton — needs LLVM/MLIR toolchain to build |
| NKL kernel DSL (§19.7) | — | planned |
| Autotuner (§19.8) | — | planned |

## `nexus_graph.py`

Pure-Python executable model of the compiler's core decisions — the cost model the
real MLIR passes will call:

1. fusion (§19.2): GEMM+bias+act+residual → epilogue; gate/up → SwiGLU merge
2. tiling + SRAM footprint vs the 2 MB NCC scratch partition (§19.3/§19.4)
3. dataflow selection (§3.6): weight-stationary for decode (M≤128), else output-stationary
4. roofline time estimate using the T1 constants (`simulator/t1/`)
5. task-summary emission mirroring the §9 task-binary header fields
6. **NXT1 task-binary emission** (`--emit`): real 64-bit instruction encodings
   (T/D/Y-type per `isa/nexus_isa_v1.md`, v1.0 erratum 1 applied) + TD64 table
   with SwiGLU pairs as `mma.group` chains; binaries load and execute in
   `simulator/t2/nexus_sim.py` via the shared codec `runtime/nxt1.py`

```bash
python3 compiler/nexus_graph.py --selftest    # assertions over MLP/decode/attention graphs + NXT1 loop
python3 compiler/nexus_graph.py --emit mlp build/mlp.nxt
python3 simulator/t2/nexus_sim.py --workload run:build/mlp.nxt
```

Sample results: prefill MLP block fuses 6 ops → 3 tasks; batch=1 decode layer selects
weight-stationary for every GEMM and confirms all are memory-bound (OI < 10 vs knee 181).
