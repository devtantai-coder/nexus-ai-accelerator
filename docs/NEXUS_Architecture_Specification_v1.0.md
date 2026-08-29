# NEXUS Architecture Specification v1.0

**AI-First Heterogeneous Accelerator — Architecture Design Document**

| | |
|---|---|
| **Document** | NEXUS Architecture Specification |
| **Version** | 1.0 (Design Target — pre-RTL) |
| **Status** | Architecture definition; no silicon, no measurements yet |
| **First-generation package** | NEXUS X1 |
| **Companion repo** | `nexus/` (rtl, isa, compiler, runtime, simulator, …) |

**Evidence-label legend (used throughout this document):**

| Label | Meaning |
|---|---|
| `[THEORETICAL]` | Derived from formulas/physics with stated assumptions; not measured |
| `[ESTIMATED]` | Engineering estimate calibrated against public industry data |
| `[MEASURED]` | Measured on real hardware (nothing in v1.0 qualifies yet) |
| `[UNKNOWN]` | Cannot be determined at this stage |
| `[HYPOTHESIS]` | Design assumption that must be validated by simulator/RTL/silicon |
| `[PRACTICAL]` | Proven feasible by prior art; prototypeable today |
| `[RESEARCH]` | Requires further research before commitment |
| `[INSUFFICIENT DATA]` | Not enough data to conclude |

> **Honesty rule:** This document contains **zero `[MEASURED]` numbers**. Every performance
> figure is `[THEORETICAL]` or `[ESTIMATED]`. No benchmark is claimed until it is run on the
> simulator (§23), FPGA prototype (§24), or silicon.

---

## Tóm tắt bằng tiếng Việt

NEXUS là kiến trúc accelerator AI dị hướng (heterogeneous), **AI-first**, không phải GPU đồ
họa. Thiết kế thế hệ đầu (gói **NEXUS X1**) gồm: 4 compute chiplet (tiến trình 3nm-class) +
1 IO die + 8 stack HBM3E (≈9.83 TB/s, 256 GB), đóng gói 2.5D bridge-class. Đỉnh tính toán
BF16 dense ≈ **1.78 PFLOPS** `[THEORETICAL]`, FP8 ≈ 3.57 PFLOPS, TDP 1200 W (tản nhiệt
nước). Triết lý cốt lõi: **Compute × Data Reuse × Bandwidth × Parallelism × Interconnect ×
Compiler** — mọi khối compute phải được nuôi dữ liệu đầy đủ (kiểm chứng bằng Roofline), ưu
tiên giảm data movement hơn tăng FLOPS lý thuyết. Điểm khác biệt: Tensor Engine systolic
+ Dynamic Precision Engine + Attention/MoE/KV-cache engine chuyên dụng + 240 MB SRAM
on-package + ISA/compiler/runtime đồng thiết kế + interconnect NXL 1.8 TB/s cho scale-up.
Toàn bộ thông số hiệu năng trong tài liệu này là ước tính lý thuyết, chưa đo đạc.

---

# PART I — PHILOSOPHY, METHOD, SYSTEM OVERVIEW

---

## 1. Architecture Philosophy & Roofline Methodology

### 1.1 The governing equation

NEXUS obeys one design law:

```
Effective Performance = Compute × Data Reuse × Memory Bandwidth
                      × Parallelism × Interconnect × Compiler
```

A tensor array that stalls is worse than no tensor array at all: it consumes area, power,
and verification effort while contributing zero throughput. Therefore **no compute block is
added unless the memory hierarchy and interconnect can feed it at ≥ 85% utilization on the
target workload mix** (enforced by roofline analysis at every design review).

### 1.2 Roofline model (normative for all design decisions)

```
Attainable Performance(P) = min( Peak_Compute,
                                 Memory_BW × Operational_Intensity(P) )
```

where Operational Intensity (OI) = FLOP (or OP) moved per byte transferred from the
**limiting** memory level. NEXUS evaluates the roofline at **four** levels, because the
binding constraint differs per engine:

| Roofline level | Bandwidth (X1, `[ESTIMATED]`) | Feeds |
|---|---|---|
| R1: HBM | 9.83 TB/s | whole package |
| R2: SLC (IO die) | ≈ 18 TB/s `[ESTIMATED]` | cross-chiplet reuse |
| R3: L2 (per chiplet) | ≈ 16 TB/s per chiplet `[ESTIMATED]` | 8 NCCs |
| R4: Local SRAM (per NCC) | ≈ 6.9 TB/s per NCC `[THEORETICAL]` | 1 Tensor Engine |

The **knee** (ridge point) of the package-level roofline at HBM:

```
OI_knee(BF16) = 1782.6 TFLOPS / 9.83 TB/s ≈ 181 FLOP/byte
OI_knee(FP8)  = 3565 TFLOPS  / 9.83 TB/s ≈ 363 OP/byte
```

`[THEORETICAL]` — derived from §26 parameters.

### 1.3 Workload arithmetic-intensity census

Design decisions are driven by this census of the target workloads (per-token/per-layer
analysis, detailed in §26):

| Workload kernel | Typical OI (FLOP/byte) | Regime on X1 (BF16) | NEXUS response |
|---|---|---|---|
| LLM prefill GEMM (large M) | 500–5000 | compute-bound | large systolic tiles, weight-stationary |
| LLM decode GEMM (batch=1) | 1–2 | **memory-bound** | FP8/FP4 weights, huge SRAM, KV engine |
| LLM decode GEMM (batch≥64) | 64–256 | transitional | continuous batching, grouped GEMM |
| FlashAttention (prefill) | 50–300 (tile-dependent) | transitional | fused Attention Engine (§6) |
| FlashAttention (decode) | 1–8 | **memory-bound** | KV cache engine, KV compression (§13) |
| MLP / SwiGLU elementwise | 0.5–2 | memory-bound | fuse into GEMM epilogue, vector engine |
| LayerNorm / RMSNorm / RoPE | < 0.5 | memory-bound | fuse; never standalone |
| MoE dispatch/combine (all-to-all) | < 1 (communication) | interconnect-bound | MoE Engine + NXL collectives (§7, §15) |
| Embedding / recommendation lookup | ≈ 0 | memory-bound | SLC residency, gather/scatter DMA |
| Diffusion conv/attention mix | 50–500 | mixed | same engines as Transformer |
| Scientific FP64 stencil | 5–20 | memory-bound | FP64 vector path (secondary, §5) |

**Corollary:** for the dominant LLM inference regime, adding MACs does nothing. The design
must instead maximize **bytes-useful-per-byte-moved**: quantization, compression, SRAM
residency, fusion, and batching support. This is why NEXUS spends area on SRAM, KV-cache
hardware, and precision engines rather than on yet more MACs (§31 priority list).

### 1.4 Decision framework (applied to every block in this spec)

1. Identify the workload kernels that use the block (§1.3 census).
2. Compute required OI and traffic at each roofline level.
3. Size the block so the **cheapest** binding constraint moves (BW before FLOPS).
4. Price the block in area/power/verification complexity (§27, §28).
5. Reject the block if benefit/cost < alternative (e.g., compiler fusion instead of hardware).

> **WHY:** Every past accelerator generation lost real-world performance not to peak-FLOPS
> shortfalls but to data starvation, precision mismatch, and communication overhead. A
> roofline-normative process forces those constraints into every decision.
> **TRADE-OFF:** Roofline-driven sizing caps peak BF16 FLOPS below what the same area of
> pure MACs would give; marketing peak numbers suffer, sustained numbers improve.
> **BOTTLENECK:** The census itself — OI values depend on model shapes and fusion quality;
> wrong census → wrong balance. Mitigation: parametric simulator (§23) re-validates balance
> across shape sweeps before RTL freeze.
> **EXPECTED BENEFIT:** ≥ 55% model-FLOPs utilization (MFU) on LLM training and near-BW-limit
> tokens/s on decode `[ESTIMATED]`, instead of the 30–45% MFU typical of under-fed designs.
> **IMPLEMENTATION DIFFICULTY:** Low for the methodology itself `[PRACTICAL]`; the risk lives
> in the per-block sizing it produces (tracked per section).

---

## 2. System Overview & Block Diagram

### 2.1 Full-stack layering

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Host CPU (x86 / ARM)                                                     │
│   PyTorch  torch.device("nexus")  │  JAX/ONNX  │  NKL kernels  │  vLLM   │
├──────────────────────────────────────────────────────────────────────────┤
│ NEXUS Software Stack                                                     │
│   NEXUS Compiler (LLVM/MLIR: graph→tiles→ISA)  │  NEXUS Runtime          │
│   (streams, graphs, memory pools, collectives) │  Driver (kernel-mode)   │
├──────────────────────────────────────────────────────────────────────────┤
│ NEXUS X1 Package (2.5D bridge-class, ≈1440 mm² silicon, 1200 W TDP)      │
│                                                                          │
│  ┌──────────────────────────── IO DIE (N6-class) ─────────────────────┐  │
│  │ Command Processor → Global Scheduler → Collective Engine           │  │
│  │ System Level Cache 48 MB │ 8× HBM3E MC+PHY │ NXL Switch (1.8 TB/s) │  │
│  │ UCIe-class host ports ×4 │ 2×800GbE │ PCIe Gen6 / CXL 3.1 │ PMU    │  │
│  └───────▲──────────▲──────────▲──────────▲───────────────────────────┘  │
│          │ 4.1 TB/s │          │          │  (UCIe-class chiplet links)  │
│  ┌───────┴───┐ ┌────┴──────┐ ┌─┴────────┐ ┌┴─────────┐   ┌───────────┐  │
│  │ COMPUTE   │ │ COMPUTE   │ │ COMPUTE  │ │ COMPUTE  │   │ 8× HBM3E  │  │
│  │ CHIPLET 0 │ │ CHIPLET 1 │ │ CHIPLET 2│ │ CHIPLET 3│   │ 8-Hi 32GB │  │
│  │ 8× NCC    │ │ 8× NCC    │ │ 8× NCC   │ │ 8× NCC   │   │ 9.83 TB/s │  │
│  │ L2 24 MB  │ │ L2 24 MB  │ │ L2 24 MB │ │ L2 24 MB │   │ 256 GB    │  │
│  │ mesh NoC  │ │ mesh NoC  │ │ mesh NoC │ │ mesh NoC │   └───────────┘  │
│  └───────────┘ └───────────┘ └──────────┘ └──────────┘                  │
└──────────────────────────────────────────────────────────────────────────┘
        │ NEXUS Link (NXL): 64× 224G PAM4 = 1.8 TB/s per package
        ▼
   Scale-up domain: 8-package tray (direct) → 64-package rack (2-tier)
   Scale-out: 2× 800GbE per package (RoCE/UEC)
```

### 2.2 NEXUS X1 — headline parameters (all `[THEORETICAL]`/`[ESTIMATED]`)

| Parameter | Value | Label |
|---|---|---|
| Package | 4 compute chiplets (N3E-class) + 1 IO die (N6-class) + 8 HBM3E, 2.5D bridge-class | `[ESTIMATED]` |
| Silicon area | ≈ 4 × 265 mm² + 380 mm² ≈ 1440 mm² | `[ESTIMATED]` (§28) |
| Compute clusters (NCC) | 32 total (8 per chiplet) | design choice |
| BF16/FP16 dense peak | 1.78 PFLOPS @ 1.7 GHz boost | `[THEORETICAL]` |
| BF16 sustained (thermal) | ≈ 1.63 PFLOPS @ 1.55 GHz | `[ESTIMATED]` |
| FP8 dense / INT8 | 3.57 PFLOPS / POPS | `[THEORETICAL]` |
| FP4 / INT4 | 7.13 PFLOPS / POPS | `[THEORETICAL]` |
| TF32 / FP32 (vector) / FP64 | 0.89 PFLOPS / 111 TFLOPS / ≈ 55 TFLOPS | `[THEORETICAL]` |
| 2:4 structured sparsity | 2× on tensor ops | `[THEORETICAL]` |
| HBM | 8× HBM3E 8-Hi 32 GB = 256 GB @ 9.83 TB/s | `[ESTIMATED]` |
| On-package SRAM | 240 MB (96 local + 96 L2 + 48 SLC) | design choice (§12) |
| Roofline knee (BF16 / FP8) | 181 / 363 OP/byte | `[THEORETICAL]` |
| Scale-up interconnect | NXL 1.8 TB/s bidirectional per package | `[ESTIMATED]` |
| Scale-out | 2× 800GbE; PCIe Gen6 x16 / CXL 3.1 | `[ESTIMATED]` |
| TDP | 1200 W liquid / 900 W air SKU | design target |
| Perf/W (BF16 dense, boost) | ≈ 1.49 TFLOPS/W | `[THEORETICAL]` |

### 2.3 Control path (how work enters the chip)

```
Host CPU → NEXUS Runtime (command encode) → Driver (doorbell, DMA of cmd ring)
→ Command Processor (IO die: parse, validate, credit-check)
→ Global Scheduler (DAG placement across 32 NCCs, SRAM/BW-aware)
→ Per-chiplet mesh dispatch → NCC task queues → execution → completion DMA/interrupt
```

The Command Processor and Global Scheduler are detailed in §18.

### 2.4 Why modular chiplets

A monolithic ~1440 mm² die is unmanufacturable (reticle ≈ 858 mm²). Splitting into
4 × 265 mm² compute chiplets yields:

* **Yield:** defect-limited yield at N3E for 265 mm² ≈ 60–75% vs < 20% for a hypothetical
  monolithic equivalent `[ESTIMATED]` — the single largest cost lever.
* **Process mix:** compute on leading-edge N3E; analog-heavy IO die on mature N6
  (SerDes/PHY density and cost favor the older node).
* **Scalability:** the same chiplet populates 1-package, 4-package and rack SKUs (§16).
* **Cost:** known-good-die test before assembly.

The price paid is chiplet-to-chiplet latency/bandwidth overhead, which the architecture
absorbs by making **all cross-chiplet traffic pass through the IO die's SLC and switch**
(NUMA-aware, §10) and by keeping parallelism granularity ≥ 1 NCC so cross-chiplet
synchronization is rare (§16).

> **WHY:** The layered host→runtime→scheduler→engine pipeline gives software a stable
> submission interface while hardware owns placement — required for persistent-kernel and
> graph-execution modes (§20) and for multi-tenant isolation.
> **TRADE-OFF:** Chiplets add ≈ 4–8% inter-die latency/energy overhead vs monolithic
> `[ESTIMATED]` and force a NUMA model that the compiler/runtime must respect.
> **BOTTLENECK:** The 4 chiplet↔IO links (4.1 TB/s raw each) are the seam; a hotspot
> pattern that concentrates traffic on one chiplet's link can stall it (§29 risk R3).
> **EXPECTED BENEFIT:** Manufacturable, yield-resilient, SKU-flexible platform; ≈ 2× better
> $/PFLOPS than a hypothetical low-yield monolithic part `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Chiplet integration (UCIe-class PHY, package co-design,
> KGD test) is high but well-trodden `[PRACTICAL]`; the NUMA-aware compiler support is the
> harder half `[RESEARCH]` (§19).

---

# PART II — COMPUTE ARCHITECTURE

---

## 3. Compute Architecture: NEXUS Compute Cluster (NCC) & Execution Model

### 3.1 Execution-model comparison (normative decision)

| Model | Strengths | Weaknesses for Transformers | Verdict |
|---|---|---|---|
| **SIMT** (GPU warps) | Best flexibility; irregular code, divergent control; huge ecosystem | Per-lane control overhead; poor energy/FLOP on dense GEMM; register-file pressure; latency-hiding needs many warps → large RF/SMEM | Front-end role only |
| **SIMD/Vector** | Energy-efficient elementwise; predictable | No reuse across lanes → GEMM needs huge BW; poor on reductions | Elementwise/norm/rope role |
| **Systolic array** | Best MAC density, energy, reuse (weight/output-stationary); small control | Rigid shape; poor on irregular ops; needs careful tiling; drain/fill overhead | Core GEMM role |
| **Dataflow (CGRA-like)** | No instruction overhead at steady state; explicit pipelining | Compiler complexity explodes; poor on control-heavy code; verification cost | Orchestration style, not substrate |
| **Pure NPU (fixed function)** | Best perf/W for frozen op set | Dies when model architectures move (MoE, new attention variants) | Rejected as sole model |

**Decision — NEXUS Hybrid Execution (NHE):** a *systolic-dominant hybrid* with
*compiler-orchestrated dataflow*:

1. **Systolic tensor arrays** execute all large GEMMs (≈ 80–90% of Transformer FLOPs).
2. **SIMD vector lanes** execute everything elementwise/reduction/normalization.
3. **Scalar RISC cores** (one per NCC) run control flow, addressing, MoE routing logic,
   and *issue asynchronous tensor/DMA operations* — SIMT-like flexibility where it pays,
   without paying warp machinery on the hot path.
4. **Dataflow is a schedule, not a substrate:** the compiler software-pipelines
   copy→compute→reduce stages using hardware async-copy engines and barriers (§19),
   choosing weight/output/activation-stationary per kernel (§3.6).

Rationale: Transformer FLOPs are 70–90% dense GEMM (QKV/O projections, MLP, expert
GEMMs) — systolic wins decisively there on energy/area. The remaining 10–30%
(softmax, norms, routing, masking, sampling) is irregular — that is where scalar+vector
flexibility is spent. We do **not** adopt SIMT as the global model because warp
divergence machinery, huge multi-warp register files, and latency-hiding buffers cost
≈ 25–40% of an SM's area/power `[ESTIMATED]` for workloads that rarely diverge.

### 3.2 NCC block diagram (one of 32)

```
                    NEXUS Compute Cluster (NCC)
┌────────────────────────────────────────────────────────────────────┐
│ Scalar Engine (4-wide OoO RISC, NEXUS ISA)      Task Scheduler     │
│   branch pred, 32× GPR, issues async ops        (8 in-flight tasks)│
│        │                                        Sync Engine        │
│        ▼                                        (barriers, flags,  │
│ Vector Engine ── 1024 lanes × 32-bit            semaphores,        │
│   2× FMA/lane/cyc, FP64/FP32/BF16/FP16/         async-group wait)  │
│   FP8/INT, reductions, permute, mask gen                           │
│        │                                                           │
│ Register File 256 KB (vector) + 32 KB (scalar)                     │
│        │                                                           │
│ ┌──────▼───────────────────────────────────────────────────────┐   │
│ │ Tensor Engine: 128×128 systolic MMA + 1 MB accumulator RF    │   │
│ │  + operand staging + Dynamic Precision Engine + Sparse unit  │   │
│ └──────▲───────────────────────────────────────────────────────┘   │
│        │                                                           │
│ Local SRAM 3 MB, 32 banks × 128 B, sw-managed scratch + L1 part   │
│        │                                                           │
│ Load/Store Engine │ DMA / Async Copy Engine │ Prefetch Engine      │
└────────────┬───────────────────────────────────────────────────────┘
             ▼  chiplet mesh (L2 24 MB shared, §13)
```

Per-NCC resources:

| Unit | Spec | Notes |
|---|---|---|
| Tensor Engine | 128×128 BF16 MAC/cycle | §4 |
| Vector Engine | 1024 lanes, 2048 FLOP/cyc FP32-equiv | §5 |
| Scalar Engine | 4-wide OoO, 1.7 GHz | control, routing |
| Vector RF | 256 KB | flop-based, 4 R + 2 W ports/bank |
| Local SRAM | 3 MB (2 MB scratch + 1 MB L1-cache partition) | §12 |
| Async copy | 2 engines: HBM→SRAM, SRAM↔SRAM/L2 | double-buffering |
| Sync | barriers (≤ 256 participants), arrive/wait flags, async-group counters | §18 |
| Task slots | 8 concurrent tasks, independent descriptors | scoreboard-managed |

### 3.3 Execution model mechanics

* A **task** = a compiler-emitted unit of work: a descriptor-driven program slice with an
  explicit resource footprint (SRAM bytes, accumulator tiles, engine mask). The Global
  Scheduler admits tasks only if resources are available (no over-subscription → no
  livelock).
* Tasks issue **async groups**: `issue {copy A tile; copy B tile} → mma → epilogue`,
  then `wait(group)`. The scalar core runs ahead; hardware tracks dependencies via the
  Sync Engine (mbarrier-style counters + memory-consistency fences).
* **No warp scheduler, no divergence reconvergence.** Conditional work is expressed as
  predicated vector ops or as separate tasks with data-dependent counts (MoE uses this).
* **Persistent kernels** are supported: a task may loop on a work queue in SRAM fed by
  DMA, used by attention decode and collective engines (§20).

### 3.4 Inference datapath (batch=1 … large batch)

Decode is memory-bound (§1.3). The NCC datapath for decode:
* weights stream HBM → SLC → L2 → local SRAM in FP8/FP4 with on-the-fly decompression
  (§8), feeding the Tensor Engine at reduced precision — the array runs at 2×/4× rate;
* KV reads are gathered by the KV Cache Engine (§13.5) directly into local SRAM;
* batch>1 turns decode GEMM into a real GEMM (M=batch): the same MMA path, no special
  hardware — only the scheduler must pack sequences (continuous batching, §20.4).

### 3.5 Training datapath

* Forward/backward GEMMs on the same MMA (BF16/FP8 with FP32 accumulate, §4.4).
* Gradient accumulation in accumulator RF, reduced across NCCs by the Sync Engine tree
  and across packages by the Collective Engine (§15.4).
* Activation recomputation is a compiler decision (§19.6); hardware contributes cheap
  re-execution (deterministic tiling → identical results, needed for numerical stability
  of recomputed attention `[HYPOTHESIS]`).
* Optimizer state (FP32 master weights, Adam moments) lives in HBM; fused optimizer
  kernels run on vector engines after gradient reduction.

### 3.6 Dataflow selection (compiler-owned, hardware-supported)

| Dataflow | When compiler picks it | Hardware support |
|---|---|---|
| Weight-stationary | decode GEMM (weights resident in SRAM/accumulator, activations stream) | SRAM residency pins, accumulator preload |
| Output-stationary | prefill GEMM, conv-like; K-loop streamed | accumulator RF as output station |
| Activation-stationary | attention (Q resident, K/V stream) | Attention Engine mode (§6) |
| Streaming | norms, elementwise chains | vector pipeline, no tiling state |
| Tiled pipelined | everything large; 2–4 stage software pipeline | async copy engines + barriers |

> **WHY:** A single execution model is provably suboptimal: GEMMs want systolic reuse,
> softmax wants vector reductions, routing wants scalar control. NHE spends each silicon
> budget where it earns most.
> **TRADE-OFF:** Compiler complexity rises sharply — the scheduler must software-pipeline
> three engine types and two DMA paths; a bad compiler wastes the hardware (§19 is the
> highest-risk workstream). Debuggability is also harder than SIMT (no uniform PC).
> **BOTTLENECK:** Task admission control: if SRAM footprints are mis-estimated by the
> compiler, utilization collapses. Mitigation: footprints are statically provable from
> descriptors (no dynamic allocation inside tasks).
> **EXPECTED BENEFIT:** 60–70% sustained tensor utilization on large-GEMM phases
> `[ESTIMATED]` vs 30–50% for naive SIMT scheduling of the same arrays; ≈ 2× better
> energy/FLOP on GEMM vs SIMT lanes `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Hardware `[PRACTICAL]` (each engine is prior art);
> the hybrid *scheduler/compiler* is `[RESEARCH]`-grade difficulty — this is the single
> biggest execution risk of the program (§29 R1).

---

## 4. Tensor Engine

### 4.1 Core MMA

The Tensor Engine (TE) is a **128×128 output-stationary systolic array** with a
1 MB accumulator register file (64 tiles of 128×128×FP32, 8 live at once) and computes:

```
D[M,N] = A[M,K] × B[K,N] + C[M,N]      (C optional; accumulator preload supported)
```

* K dimension streams through the array (128 per cycle); M/N tiled at 128.
* Operand staging: 2× 64 KB FIFOs (A row-broadcast, B column-stream) fed from local SRAM
  at 4 KB/cycle — 8× the minimum needed, so bank conflicts never gate the array
  `[THEORETICAL]`.
* Fill/drain overhead: 128-cycle ramp per tile; amortized to < 2% for K ≥ 8192 tiles
  `[THEORETICAL]`.

### 4.2 Native formats and rates (per TE, relative to BF16)

| Format | Rate vs BF16 | Accumulate | Notes |
|---|---|---|---|
| FP64 | 1/64 (via vector path primarily) | FP64 | scientific secondary (§5) |
| FP32 | via 3-pass TF32 split ≈ 1/3 effective `[HYPOTHESIS]` | FP32 | accuracy mode |
| TF32 | 1/2 | FP32 | training default for FP32 models |
| BF16 / FP16 | 1× | FP32 (or FP16 opt.) | training/inference default |
| FP8 (E4M3/E5M2) | 2× | FP16/FP32 selectable | training fwd, inference |
| FP4 (E2M1, MXFP4/NVFP4-class block formats) | 4× | FP32 | inference weights `[RESEARCH]` for training |
| INT8 | 2× | INT32 | quantized inference |
| INT4 | 4× | INT32 | weight-only quant inference |

Mixed-operand MMA is native (e.g., A=FP8 activations × B=FP4 weights with per-block
scales applied in the epilogue multiplier tree, §8).

### 4.3 GEMM variants (all descriptor-driven, no re-synthesis)

| Variant | Mechanism |
|---|---|
| Dense GEMM | baseline |
| Batched GEMM | batch stride in descriptor; batch loop in scalar core |
| **Grouped GEMM** (MoE) | descriptor *list*: up to 256 (ptrs, M, N, K) triples; TE drains groups back-to-back with per-group scales — the MoE workhorse (§7) |
| Strided/sliced GEMM | arbitrary 4D strides (heads, KV splits) |
| Sparse GEMM (2:4) | metadata sideband skips 50% of MACs (§9) |
| Block-sparse GEMM | block mask bitmap in descriptor; empty blocks skipped entirely (§9) |

### 4.4 Transformer-specific optimizations

* **QKV projection fusion:** one grouped GEMM with 3 output descriptors (Q/K/V share the
  input tile → input loaded once, 3× reuse) `[PRACTICAL]`.
* **MLP/SwiGLU epilogue:** gate/up projections share input tile; `silu(gate)×up` computed
  in the epilogue vector pipe before writeback — halves activation traffic.
* **Attention:** handled by the Attention Engine (§6), which *reuses the same accumulator
  RF and epilogue* — the TE is not bypassed, it is specialized.
* **MoE experts:** grouped GEMM + per-expert scale factors (§7).

### 4.5 Descriptor format (64-byte tensor descriptor, TD64)

```
TD64 { base_ptr:48, leading_dim:16, stride{4}:16×4, extent{M,N,K}:16×3,
       fmt_A:4, fmt_B:4, fmt_acc:4, scale_mode:4 (per-tensor/channel/token/block),
       scale_ptr:48, sparsity_mode:2, mask_mode:3, flags:8, group_next:16 }
```

Descriptors make the ISA CISC where it pays (one `mma.desc` instruction replaces
hundreds of address computations) and let the Global Scheduler introspect memory
footprints without executing the kernel (§18).

> **WHY:** GEMM is 80–90% of Transformer FLOPs; a dedicated, descriptor-driven systolic
> engine is the only way to approach the energy floor (~0.45 pJ/MAC `[ESTIMATED]` vs
> ~3–5 pJ/MAC for SIMT lanes).
> **TRADE-OFF:** Rigid 128-granularity tiles waste ≤ 25% on ragged shapes (small M in
> decode, uneven MoE groups); mitigated by grouped descriptors + half-tile mode
> (64-wide) at 1/2 rate `[HYPOTHESIS]`.
> **BOTTLENECK:** Accumulator RF (1 MB) is the most area-expensive TE structure and the
> first thing to saturate on large-N tiles; epilogue drain must overlap next MMA (§19
> pipelining) or utilization drops ~15% `[ESTIMATED]`.
> **EXPECTED BENEFIT:** 1.78 PFLOPS BF16 in ≈ 21 mm² (4 chiplets combined MAC+accu+ctrl)
> `[ESTIMATED]`; ≥ 65% of peak on K≥ 4096 dense GEMM `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Systolic core `[PRACTICAL]`; mixed-format MAC with
> block-scaled FP4 and 2:4 skip logic is moderately hard `[PRACTICAL]`; FP32-via-TF32
> accuracy equivalence needs validation `[RESEARCH]`.

---

## 5. Vector Engine

### 5.1 Design

* **1024 lanes × 32-bit**, 2 FMA/lane/cycle → 2048 FLOP/cycle (3.48 TFLOPS FP32 @1.7 GHz
  per NCC; 111 TFLOPS FP32 package-wide `[THEORETICAL]`).
* Native element widths: FP64 (1/4 rate), FP32, TF32, BF16, FP16, FP8 (E4M3/E5M2),
  FP4 (packed, with block-scale apply), INT64/32/16/8/4.
* Fixed-function units per lane group: **reduction tree** (sum/max/min/argmax, log-depth),
  **reciprocal/exp/tanh approximation** (piecewise, 14-bit + 2 Newton iterations for
  softmax/GELU accuracy `[HYPOTHESIS]`), **permute/cross-lane shuffle**, **mask
  generation** (causal/window patterns for attention, §6), **RoPE** rotate-and-mix.
* Gather/scatter with 64-element index vector (embedding, MoE token routing).
* Predication per 32-lane group (no per-lane divergence cost).

### 5.2 Role split vs Tensor Engine

The vector engine never does large GEMMs; the tensor engine never does reductions.
Everything else (LayerNorm/RMSNorm, softmax partial reductions, sampling/top-k per row,
quantize/dequantize, packing, position encoding) is vector work, and the compiler fuses
it into GEMM prologues/epilogues wherever possible so standalone vector passes over HBM
data are rare (§19.4).

### 5.3 Scalar Engine (companion)

4-wide out-of-order RISC implementing the scalar subset of NEXUS ISA (§17): branches,
address generation, descriptor construction, MoE router arithmetic, loop control,
async-group issue/wait. 32 KB I-cache + 32 KB D-cache (from the L1 partition). One
scalar core per NCC — deliberately *not* one per tensor engine pair as in GPUs: control
work is sparse once kernels are descriptor-driven.

> **WHY:** Elementwise/norm/softmax kernels are 100% memory-bound; executing them at
> HBM-bandwidth speed with fused special functions removes them as latency contributors
> and keeps them off the HBM path entirely when fused.
> **TRADE-OFF:** 111 TFLOPS FP32 is modest next to the 1.78 PFLOPS tensor peak — FP32-heavy
> legacy workloads (some CNN/scientific codes) will be vector-bound. Accepted: that is the
> workload mix decision of §1.
> **BOTTLENECK:** Vector RF bandwidth (256 KB, 4R2W) limits reduction-heavy kernels;
> the reduction tree and SRAM direct-path relieve it `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** Fused epilogues remove an estimated 15–30% of end-to-end HBM
> traffic on Transformer training vs unfused execution `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` — conventional wide SIMD with known
> verification patterns; only the FP4/scale-apply lane logic is new.

---

## 6. Attention (Transformer) Engine

### 6.1 Fused pipeline (FlashAttention-class, hardware-assisted)

The Attention Engine is a **mode of the Tensor Engine plus dedicated side hardware**, not
a separate array — it exists to eliminate HBM round-trips:

```
Q tile (resident in accumulator RF)          K, V tiles (streamed SRAM→TE)
        │                                          │
        ▼                                          ▼
   S = Q×Kᵀ  (TE, FP32 accumulate)  ←── K tile via async copy
        │
   Scale (1/√d) + Mask (generated, never materialized)
        │
   Online softmax: running max/sum in side registers (FA2 algorithm)
        │
   P×V accumulate into same accumulator RF  ←── V tile via async copy
        │
   Epilogue: output scale, optional dropout, writeback (or stay on-chip → next layer)
```

* **Online softmax** (Milakov–Gimelshein / FlashAttention-2 rescaling) in a 128-wide
  reduction unit; no N×N score tile ever touches HBM.
* **Mask generator** synthesizes causal / sliding-window / GQA / MQA / custom-alibi masks
  from 8 parameters per instruction — zero mask-matrix traffic, O(1) storage.
* Tile sizes: Q tile 128×d, K/V streamed in 128-row blocks; d ∈ {64, 128, 192, 256}
  natively (d=576 DeepSeek-class MLA handled as 128+… decomposition `[HYPOTHESIS]`).

### 6.2 HBM traffic analysis (why this engine exists)

For sequence length N, head dim d, SRAM size M (per NCC ≈ 2 MB usable):

```
Naive attention:   Θ(N·d + N²) bytes          ← N² score matrix materialized
Fused (FA-class):  Θ(N²·d² / M) bytes         ← FA paper bound
NEXUS target:      additionally KV compressed (§13.5) and KV resident across layers
                   when batch·ctx fits in SLC (prefix caching, §13.5)
```

At N=32K, d=128, M=2 MB: naive ≈ 2 GB/head-layer of score traffic; fused ≈ 32 MB
`[THEORETICAL]` — a ~60× HBM traffic reduction, which at 9.83 TB/s is the difference
between compute-bound and memory-bound prefill.

### 6.3 Supported variants

causal, non-causal, sliding-window (any window), GQA (any KV-head ratio), MQA,
soft-capping (Gemma-class), ALiBi slopes, sliding-chunk for ring/sequence parallelism,
cross-attention (encoder-decoder), and **sparse attention patterns** via block-mask
descriptors (§9.3). MLA/MTP-style latent attention: supported via decomposed GEMM path,
dedicated fusion `[RESEARCH]`.

### 6.4 Decode-mode specialization

For decode (query length 1), the engine switches to **KV-stationary** mode: K/V pages are
gathered by the KV Cache Engine (§13.5) into local SRAM; the TE runs at FP8/INT8 KV with
the vector engine doing softmax; a persistent kernel loops over KV pages so launch
overhead is zero across continuous-batching iterations (§20.4).

> **WHY:** Attention is the only Transformer kernel whose naive form is quadratic in
> traffic; fusing it in hardware guarantees the FA bound for *all* users (no reliance on
> hand-written kernels) and enables mask-free, KV-compressed execution.
> **TRADE-OFF:** A fused hardware path is less flexible than software FA: exotic score
> modifications (e.g., learned biases per head) fall back to a slower vector-assisted mode.
> Escape hatch: the engine exposes a "user epilogue hook" (small vector snippet injected
> between scale and softmax) `[HYPOTHESIS]`.
> **BOTTLENECK:** Online-softmax rescaling multiplies accumulate tiles mid-flight; the
> rescale bandwidth across the 1 MB accumulator RF must be ≥ 2× MMA drain rate or the
> pipeline bubbles `[HYPOTHESIS]` — this is the engine's critical RTL path.
> **EXPECTED BENEFIT:** Prefill attention at ≥ 60% tensor utilization up to N=128K;
> decode attention HBM traffic reduced 2–4× further by KV compression `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Algorithm `[PRACTICAL]` (FA2 is proven); the
> accumulator-rescale microarchitecture and user-hook safety are `[RESEARCH]`.

---

## 7. MoE Engine

### 7.1 The MoE cost structure

Per MoE layer with E experts, top-k routing, T tokens, hidden h, expert FFN ratio r:

```
Routing:        T×E scores + top-k sort            (tiny FLOPs, irregular memory)
Dispatch:       all-to-all of T×k token copies     (communication-bound)
Expert GEMMs:   grouped GEMM, group sizes ~ T·k/E  (compute, but ragged)
Combine:        all-to-all back + weighted sum     (communication-bound)
```

The killer is **irregularity + communication**, not FLOPs. NEXUS dedicates hardware to
each:

### 7.2 Hardware blocks

1. **Router Unit (per chiplet):** computes T×E logits (small GEMM on TE), then a
   **bitonic top-k network** (k ≤ 8, E ≤ 512) producing sorted (expert, token-list)
   pairs in ≤ 32 cycles/1024 tokens `[THEORETICAL]`. Auxiliary load-balance loss terms
   computed in the vector engine.
2. **Token Permutation Crossbar:** gathers token rows from SRAM into expert-contiguous
   buffers using the token-list as index — a hardware gather that would cost dozens of
   vector instructions per token; also generates the inverse permutation for combine.
3. **Grouped-GEMM feeder:** feeds the TE descriptor list (§4.3) with per-expert M counts;
   **expert packing** merges small groups into shared tiles with block masks (§9) so
   ragged groups don't halve utilization.
4. **Capacity & spill manager:** hardware counters track per-expert token counts vs
   capacity; overflow tokens are flagged (drop or reroute per policy) without host
   round-trips.
5. **All-to-all offload (IO die Collective Engine, §15.4):** inter-package token exchange
   runs on NXL with direct HBM↔NXL DMA — tokens never transit the host or the scalar
   cores; the collective engine performs the weighted combine reduction in-network.

### 7.3 Load balancing

* Hardware exports per-expert occupancy histograms to the runtime every layer
  (zero-cost sideband counters).
* The runtime/compiler applies expert-capacity factors and optional **expert placement
  migration** across packages between iterations (weights move during pipeline bubbles)
  `[HYPOTHESIS]`.

### 7.4 Scaling note

Expert parallelism across N packages splits E experts; all-to-all volume per layer is
T·k·h·2 bytes × (N−1)/N. At T=4096, h=8192, k=8, N=8: ≈ 4.3 GB/layer/package-pair batch —
this is why NXL must be 1.8 TB/s-class and why the collective engine must overlap
all-to-all with the next layer's attention (§18 scheduling) `[ESTIMATED]`.

> **WHY:** Frontier models are MoE; software-only MoE spends 10–30% of step time in
> routing/permutation/all-to-all `[ESTIMATED]`. Dedicated hardware attacks exactly that.
> **TRADE-OFF:** The Router Unit + crossbar are nearly idle outside MoE layers (~5% of
> area of a chiplet `[ESTIMATED]`); dense-only models pay for unused silicon. Accepted:
> the target mix (§1) is MoE-heavy.
> **BOTTLENECK:** Inter-package all-to-all bandwidth, not on-chip logic — at > 16
> packages the 2-tier NXL fabric becomes the binding constraint (§16.3).
> **EXPECTED BENEFIT:** MoE layer overhead (routing+permute+combine on-chip) < 5% of
> expert-GEMM time `[ESTIMATED]`; end-to-end MoE training step ≈ 1.2–1.4× dense-equivalent
> throughput per active parameter `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Router/top-k/crossbar `[PRACTICAL]`; expert migration
> and in-network combine correctness under failures `[RESEARCH]`.

---

## 8. Dynamic Precision Engine (DPE) & Quantization/Compression Engine

### 8.1 Dynamic Precision Engine — hardware statistics + runtime decision

The DPE is the precision-control plane. It has two halves:

**A. Statistics collectors (hardware, zero-overhead):** every TE/VE writeback path taps
the data stream to maintain per-tensor/per-channel/per-token digests:
* absmax, running variance (Welford), histogram (256 bins, log-spaced), outlier count.
* Digests are written to a small SRAM table and DMA'd to the runtime; cost < 0.5% of
  writeback energy `[ESTIMATED]`.

**B. Precision selector (runtime/compiler policy, not hardcoded):** given digests +
declared accuracy budget (per-tensor `atol`/`rtol` or task-level "training"/"inference"
mode), the runtime picks from the ladder:

```
FP32 → TF32 → BF16/FP16 → FP8(E4M3/E5M2) → FP4(MXFP4/NVFP4-class) → INT8 → INT4
```

and programs the TD64 descriptors accordingly. Rules enforced by hardware, not
convention:
* **Accumulation precision is independently selectable** (FP8 inputs with FP32 accumulate
  is the default training-forward mode).
* **Scaling granularity:** per-tensor, per-channel (weights), per-token (activations,
  row-wise), per-block (16/32-element blocks for FP4/INT4, scale stored beside block).
* **Guard rails:** if a digest shows overflow risk (absmax vs format range with
  margin < 2×), hardware raises a precision-exception flag; the runtime can (a) promote
  the tensor one rung, (b) rescale, or (c) log — it never silently saturates.

### 8.2 Quantization Engine (datapath)

Fixed-function units colocated with each TE and at the SLC:
* **Quantize/dequantize** between any two rungs, applying scale/zero-point tables;
  runs in the writeback path (free when fused) or standalone over SRAM.
* **Weight decompression for decode:** FP4/INT4 weights expand to FP8 at the L2→SRAM
  boundary, so HBM traffic stays at 4-bit while the TE sees 8-bit (weight-stationary
  decode, §3.4).
* **KV-cache quantization** paths (FP8/INT8/INT4 KV) with per-head scales (§13.5).

### 8.3 Compression Engine (traffic reducer)

Lossless, hardware, line-granularity:
* **Zero-value compression:** run-length of exact zeros + near-zero thresholding with
  residual keep-list (lossy mode, compiler-gated) — typical 1.2–1.6× on activations,
  2–4× on sparse gradients `[ESTIMATED]`.
* **Dictionary/byte-pattern compression** (LZ-class, 64 B lines) for embedding tables
  and KV pages: 1.3–2× `[ESTIMATED]`.
* Applied on **HBM writes/reads, NXL packets, and gradient reduction streams** — the
  same engine serves memory and interconnect (§15.4: in-network reduction compresses
  partial sums).
* Compression is *opportunistic*: the memory controller stores a per-line size tag;
  misses on compressed lines expand inline. No correctness dependency on ratio.

> **WHY:** Precision is the largest single lever on memory-bound inference (4-bit weights
> move 4× less data than BF16) and a major training lever (FP8). Making it
> statistics-driven and guard-railed keeps accuracy honest — no "TOPS by saturation".
> **TRADE-OFF:** Statistics taps + scale tables cost ≈ 3% extra writeback energy and
> ~1 MB SRAM per chiplet `[ESTIMATED]`; compression adds ~2 cycles/line latency on
> expansion paths. FP4 training accuracy is not settled industry-wide.
> **BOTTLENECK:** Scale-table management for per-token/per-block granularities at batch
> scale — table bandwidth, not math, is the limit `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** 2–4× decode throughput vs BF16-weight baseline at ≤ 1% accuracy
> delta on LLMs `[ESTIMATED]` (industry FP8/FP4 results); 1.3–1.6× effective HBM and NXL
> bandwidth from lossless compression `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** FP8/INT8 quant + scaling `[PRACTICAL]`; FP4 block
> formats and training-time QAT integration `[RESEARCH]`; compression ratio claims are
> workload-dependent `[INSUFFICIENT DATA]` until benchmarked (§29).

---

## 9. Sparse Engine

### 9.1 Supported sparsity classes

| Class | Support | Mechanism |
|---|---|---|
| 2:4 structured | native in TE | 2-bit metadata per 4 elements; MAC skip at full pipeline rate → 2× throughput |
| Block-sparse (128×128 / 64×64 blocks) | native in TE + attention | block bitmap in TD64; empty blocks fully skipped (energy + time) |
| Sparse attention (block masks) | Attention Engine | mask = block bitmap, not element mask (§6.3) |
| Unstructured arbitrary | **not accelerated** | falls back to dense — deliberate decision |

### 9.2 Dense-vs-sparse decision is compiler-owned

The compiler picks sparse execution only when its cost model says yes:

```
speedup_sparse = 1 / ( (1−s_effective) + metadata_overhead + reformat_cost )
use sparse iff speedup_sparse > 1.15 AND accuracy check passes
```

where `s_effective` is *block-aligned* sparsity (unstructured 50% sparsity may yield
< 20% block sparsity). Reformat (dense→2:4) is a hardware pass over SRAM; if weights are
already stored sparse in HBM, metadata streams beside data at 6.25% bandwidth cost.

### 9.3 Training-side sparsity

Gradient sparsity (top-k gradient communication, sparse all-reduce) is supported in the
Collective Engine: only non-zero gradient blocks cross NXL, with index sidebands
`[HYPOTHESIS]` — matches emerging sparse-communication results but is not a v1.0
correctness dependency.

> **WHY:** Structured sparsity is a free 2× where models are pruned/trained for it;
> block sparsity matches attention masks and MoE activation patterns naturally.
> **TRADE-OFF:** Metadata paths widen operand buses ~8% and complicate the MAC skip
> logic; unstructured sparsity (the research frontier) is explicitly *not* chased —
> its index overhead usually loses to dense at tensor granularity `[ESTIMATED]`.
> **BOTTLENECK:** Sparsity *variance* across tiles causes ragged completion times →
> load imbalance across NCCs; the scheduler pairs sparse and dense tasks (§18).
> **EXPECTED BENEFIT:** 1.7–1.9× on pruned inference models `[ESTIMATED]`; 1.2–1.5×
> HBM traffic reduction on block-sparse attention `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** 2:4 `[PRACTICAL]` (industry precedent); block-sparse
> GEMM with dynamic masks `[PRACTICAL]`; accuracy-preserving sparsification tooling is
> a compiler/research problem `[RESEARCH]`.

---

# PART III — MEMORY ARCHITECTURE

---

## 10. Memory Hierarchy

### 10.1 Levels, sizes, bandwidths, latencies

All bandwidth/latency figures `[ESTIMATED]` unless marked `[THEORETICAL]` (derived from
clock × width).

| Level | Size (package) | BW (aggregate) | Latency | Managed by |
|---|---|---|---|---|
| Accumulator RF (in TE) | 32 MB (1 MB × 32) | ≈ 2 PB/s equiv `[THEORETICAL]` | 0–1 cyc | hardware (MMA) |
| Vector RF | 8 MB | ≈ 700 TB/s `[THEORETICAL]` | 1 cyc | compiler |
| Local SRAM per NCC | 96 MB (3 MB × 32) | 6.9 TB/s each → 221 TB/s `[THEORETICAL]` | ~8 cyc | **software (compiler)** |
| L1 partition (in local SRAM) | 32 MB (1 MB × 32) | as above | ~8 cyc | hardware cache |
| L2 per chiplet | 96 MB (24 MB × 4) | ~16 TB/s each | ~30 cyc | hardware cache |
| SLC (IO die) | 48 MB | ~18 TB/s | ~60 cyc + link | hardware, NUMA-aware |
| HBM3E | 256 GB | 9.83 TB/s | ~120–150 cyc | hardware MC |
| Host memory (CXL/PCIe) | TB-class | 128 GB/s (PCIe6 x16) / CXL.mem | µs-class | OS/runtime |

Design rule: **each level must supply ≥ 1.5× the demand of the level above at the
target OI**, verified per roofline level (§1.2).

### 10.2 Coexistence of software-managed and hardware-managed memory

NEXUS deliberately keeps **both**:
* **Software-managed scratchpad** (the 2 MB scratch partition of each NCC's local SRAM):
  compiler places tiles, double buffers, KV pages here with *guaranteed* bandwidth and
  zero conflict surprises — this is what makes the systolic array deterministic.
* **Hardware caches** (L1 partition, L2, SLC): for everything the compiler cannot
  statically bound — gathers, embedding lookups, host-shared buffers, code.

Address space is unified (48-bit device VA); the runtime allocator can pin buffers to
SRAM ("resident tensors": weights of hot layers, KV pools) — pinning is advisory and
the Global Scheduler enforces capacity (§18).

### 10.3 NUMA model (chiplet reality, exposed honestly)

* Every cache line carries a **home-chiplet tag** (HBM channel → chiplet affinity map).
* The Global Scheduler places tasks on the chiplet that owns their data's home channels
  whenever possible; cross-chiplet access via the IO-die switch costs +~25 ns and
  consumes switch bandwidth — the compiler is told the topology and schedules
  reductions/collectives to meet at the IO die (§15).
* Interleaving modes: 256 B fine-grain (default, max BW) / 4 KB page-grain (for
  locality-critical tensors).

### 10.4 Data-movement machinery

* **Async Copy Engines:** 2 per NCC (HBM→SRAM, SRAM↔L2/SLC) + 1 per chiplet (L2↔SLC/HBM
  bulk). All descriptor-driven, all raise arrival barriers (no polling).
* **Prefetch engine:** per-NCC stride/stream detector + compiler `prefetch` hints;
  prefetches into L1 partition only (never pollutes scratch).
* **Coalescing:** vector gathers coalesce at the LSU into 64 B sectors; HBM MC merges
  to 128 B rows.
* **Memory pipeline:** every hot kernel is a 3-stage software pipeline
  (copy-in → compute → copy-out) with independent barriers; the scheduler guarantees
  copy engines and MMA never contend for the same SRAM bank set (bank-affine tiling,
  §12.3).

> **WHY:** "Keep data close to compute" is the only durable answer to the memory wall:
> the 240 MB on-package SRAM holds a 70B-model's KV for dozens of sequences or a full
> MoE layer's hot experts, converting HBM-bound kernels into SRAM-bound ones (≈ 20× the
> bandwidth).
> **TRADE-OFF:** Software-managed SRAM shifts enormous burden to the compiler (buffer
> liveness, bank conflicts, double buffering) — the #1 program risk (§29 R1). Hybrid
> (scratch + caches) costs more total area than either pure scheme.
> **BOTTLENECK:** SLC↔compute-chiplet links concentrate cross-chiplet traffic; a
> NUMA-unaware workload can collapse effective BW to ~40% `[HYPOTHESIS]` — hence the
> scheduler's data-affinity placement is mandatory, not optional.
> **EXPECTED BENEFIT:** Effective bandwidth seen by kernels ≈ 2–5× raw HBM BW on
> reuse-heavy phases `[ESTIMATED]`; HBM traffic cut 30–50% vs a cache-only hierarchy on
> LLM training `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Hierarchy mechanics `[PRACTICAL]`; compiler SRAM
> allocation quality `[RESEARCH]`.

---

## 11. HBM Subsystem

### 11.1 Derivation (no magic numbers)

1. **Package/thermal envelope:** 2.5D bridge-class package, 8 HBM sites (physical limit
   of the ~2700 mm² package class with 4 chiplets `[ESTIMATED]`).
2. **Memory choice:** HBM3E 8-Hi, 32 GB/stack (32 Gb dies) — shipping-class 2025–2026
   parts `[PRACTICAL]`. 12-Hi/36 GB stacks are pin-compatible upgrade path (§30).
3. **Per-stack bandwidth:** 1024-bit interface × 9.6 Gbps/pin = 1.2288 TB/s
   `[THEORETICAL]` — within published HBM3E specs (9.2–9.8 Gbps shipping, 10+ roadmap).
4. **Total:** 8 × 1.2288 = **9.83 TB/s**, capacity **256 GB** `[THEORETICAL]`.
5. **Balance check (roofline):** BF16 knee = 181 FLOP/byte (§1.2). Large-tile GEMMs run
   at OI 500+ → compute-bound ✔; decode at OI 1–2 → memory-bound by design, addressed by
   precision (§8) and SRAM (§12), **not** by more MACs ✔. The compute/BW ratio is
   deliberately ~2× more BW-favorable than the most compute-heavy competitor parts,
   trading marketing peak for sustained utilization `[ESTIMATED]`.

### 11.2 Controller & PHY design

* **8 memory controllers** on the IO die, one per stack; each: 16 pseudo-channels,
  FR-FCFS scheduling with row-buffer-hit-first policy, per-bank refresh staggering,
  read/write turnaround batching (≥ 32-command groups to amortize bus turnaround).
* **ECC:** on-die ECC (HBM3E standard) + **SEC-DED link ECC** at the MC + CRC on every
  burst + background scrub (patrol reads at 1% BW budget); device-level page retirement
  exposed to runtime.
* **Target efficiency:** ≥ 82% of peak at mixed R/W 64/32, ≥ 90% on streaming reads
  `[ESTIMATED]` → effective 8.1–8.8 TB/s.
* **Power gating:** idle stacks enter HBM self-refresh with 10 µs-class wake; the
  runtime declares "cold" memory regions (e.g., optimizer state between steps).
* **Channel hashing:** 256 B interleave across 128 pseudo-channels with XOR hashing to
  defeat adversarial stride patterns.

### 11.3 HBM power

PHY ≈ 3.5 pJ/bit `[ESTIMATED]` → ≈ 275 W at full 78.6 Tb/s — the single largest
non-compute power term; the budget (§27) therefore assumes **average** HBM utilization
of ~75% on the target mix and gates unused stacks.

> **WHY:** HBM is the only memory class with the BW density to feed 32 tensor engines;
> the derivation above keeps the spec honest — bandwidth is a package/PHY fact, not a
> wish.
> **TRADE-OFF:** 256 GB is less capacity than some 192 GB+8-stack rivals offer via 12-Hi;
> we take 8-Hi for thermal/yield at launch and ride the stack-height roadmap. 8 sites cap
> total BW; going wider requires a bigger package (X2, §30).
> **BOTTLENECK:** Row-buffer misses on gather-heavy traffic (embedding, MoE dispatch) can
> drop efficiency to ~60% `[ESTIMATED]`; mitigations: SLC absorption, channel hashing,
> and gather coalescing (§10.4).
> **EXPECTED BENEFIT:** 8.1–8.8 TB/s effective `[ESTIMATED]`; 256 GB fits a full 70B
> dense model in FP8 with KV headroom, or a 400B MoE model's active experts + KV.
> **IMPLEMENTATION DIFFICULTY:** HBM3E PHY/MC integration is vendor-IP-assisted and
> `[PRACTICAL]`; achieving > 85% sustained efficiency on real mixes is tuning work
> `[PRACTICAL]`.

---

## 12. On-Package SRAM Architecture

### 12.1 Budget and placement (240 MB total)

| Block | Size | Location | Rationale |
|---|---|---|---|
| Local SRAM (scratch+L1) | 3 MB × 32 NCC = 96 MB | compute chiplets, N3E | feeds TEs; must be near-array |
| L2 | 24 MB × 4 = 96 MB | compute chiplets | cross-NCC reuse, coherence |
| SLC | 48 MB | IO die, N6 | cross-chiplet reuse, HBM victim/prefetch, KV spill |

Sizing logic (not arbitrary): local SRAM ≥ one attention working set (Q,K,V tiles for
d=128 at N_tile=128 with 3-stage pipeline ≈ 0.4 MB) **plus** one decode weight-slice
(≈ 1 MB of FP4 weights per layer-section) → 3 MB is the smallest size that keeps both
regimes streaming `[THEORETICAL]`. L2 sized at 8× local (captures cross-NCC weight reuse
within a chiplet). SLC sized to hold ≥ 1 full MoE layer's hot expert weights (E_active ×
expert-size at FP8 ≈ 30–45 MB for frontier-class MoE `[ESTIMATED]`).

### 12.2 SRAM circuit choices

* **Local SRAM:** 32 banks × 128 B line, single-port bitcells with **time-multiplexed
  R/W slots** (2:1 read priority), compiled at N3E HD bitcell (~0.021 µm²) → effective
  ~0.55 mm²/MB with periphery/redundancy `[ESTIMATED]`.
* **L2/SLC:** 2-port tag + 1-port data, way-predicted, with **drowsy voltage modes**
  (retention at 0.55 V for idle ways) `[ESTIMATED]` 30–40% leakage cut.
* Redundancy: row/column repair on all arrays; post-bond fuse + sram BIST.

### 12.3 Bank-conflict-free tiling (contract between compiler and hardware)

The compiler assigns each tile a **bank-affine layout**: address bit permutation
parameters are part of the TD64 descriptor, so the TE's operand fetch pattern is
guaranteed conflict-free by construction for the 16 canonical tile shapes. Non-canonical
accesses (vector gathers) accept conflicts and are measured by a per-bank conflict
counter (profiler-visible, §20.6).

### 12.4 Area/power cost (honest accounting)

* Area: 96 MB @ ~0.55 mm²/MB (N3E) ≈ 53 mm²; L2 96 MB ≈ 53 mm²; SLC 48 MB @ ~0.8 mm²/MB
  (N6) ≈ 38 mm² → **≈ 144 mm² ≈ 10% of total silicon** `[ESTIMATED]`.
* Power: access-dominated; at target activity ≈ 150–190 W across all SRAM `[ESTIMATED]`
  (§27). Leakage at N3E is significant (~15–20% of SRAM power) — drowsy modes matter.
* **Diminishing returns:** doubling local SRAM to 6 MB buys < 5% end-to-end on the
  census workloads (tiles already fit; decode is weight-stream-bound) while costing
  ~26 mm² and ~40 W `[ESTIMATED]` → rejected. SRAM is sized by roofline, not by maximum.

> **WHY:** SRAM is the only lever that simultaneously raises effective BW, cuts HBM
> energy (HBM access ≈ 25 pJ/B vs SRAM ≈ 3 pJ/B `[ESTIMATED]`), and enables KV/weight
> residency — the three biggest inference wins.
> **TRADE-OFF:** 10% of silicon and ~15% of power budget go to SRAM that marketing sheets
> don't count as "compute"; N3E SRAM is also among the least-scaled structures on the
> node (poor bitcell scaling), so this is expensive area.
> **BOTTLENECK:** Local SRAM ports: a single-port banked design can starve the TE if the
> compiler schedules copy-in and MMA reads on the same banks — the bank-affine contract
> (§12.3) is the mitigation and must be enforced by the compiler.
> **EXPECTED BENEFIT:** 30–50% HBM traffic reduction on training; 2–4× KV residency
> capacity vs cache-only designs; ~8× energy/byte advantage for reused data
> `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Circuits `[PRACTICAL]`; the bank-affine compiler
> contract is `[RESEARCH]`-grade (novel, unproven at this scale).

---

## 13. Cache Architecture (incl. KV Cache Engine)

### 13.1 L1 partition (per NCC, 1 MB of the 3 MB local SRAM)

* Hardware-managed, 4-way, 128 B lines, write-back; serves scalar/vector loads,
  descriptor fetch, and prefetch targets.
* **Non-coherent across NCCs** by design — coherence domain is L2. Rationale: scalar/vector
  L1 traffic is control-ish; cross-NCC sharing happens at tile granularity, which the
  compiler moves explicitly (no false sharing, no snoop power).

### 13.2 L2 (per chiplet, 24 MB)

* 12 slices × 2 MB, 16-way, directory-based coherence across the chiplet's 8 NCCs.
* **Tensor-aware policies:** line priority bits from TD64 descriptors (weight lines =
  high-retention, activation lines = streaming/bypass option); per-slice bypass decision
  prevents one-pass data (e.g., gradient write-out) from evicting hot weights.
* Victim path to SLC instead of straight eviction (captures cross-chiplet reuse).

### 13.3 SLC (IO die, 48 MB)

* 16-way, NUMA-tagged (§10.3); acts as (a) last-level cache for HBM, (b) **staging
  buffer for collectives** (all-reduce partials land here, §15.4), (c) **KV spill cache**
  (§13.5), (d) prefetch target for HBM streams.
* Partitionable by the runtime: e.g., 32 MB KV + 16 MB cache during inference serving.

### 13.4 Coherence summary

```
L1 (per-NCC, non-coherent) ⊂ L2 (per-chiplet, directory coherent) ⊂ SLC (package,
tagged home-node, inclusive-of-victims) ⊂ HBM (point of coherence for host/CXL)
```
Host-visible coherence via CXL 3.1 / PCIe ATS over the IO die — host CPU may map device
HBM with cacheable semantics for control structures only (bulk data stays device-side).

### 13.5 KV Cache Engine (the inference-critical subsystem)

A dedicated controller (per package, in the IO die, with per-chiplet satellites) that
treats KV cache as a **first-class virtual memory object**:

* **Paged KV (vLLM/PagedAttention-class):** KV is allocated in 16-token pages; a
  hardware page-table walker (tables cached in SLC) translates (seq, token) → physical
  page in HBM/SLC. Attention reads become **page-list gathers** executed by the KV
  engine's DMA, not by general loads — contiguous DRAM bursts despite logical scatter.
* **Precision-per-KV:** each page carries format metadata (BF16/FP8/INT8/INT4 + per-head
  scale) — quantized KV (§8.2) with no software bookkeeping in the hot path.
* **Compression:** zero-skip + dictionary on KV pages (§8.3); typical 1.4–2× effective
  capacity `[ESTIMATED]`.
* **Prefix caching:** content-hash (rolling hash of token blocks, computed in the KV
  engine) → physical page map; identical prefixes across requests share pages with
  refcounts. Hit = zero HBM reads for the prefix.
* **Sequence management hardware:** per-sequence state (length, page list head, format,
  priority) in an on-die table (64K sequences); continuous-batching add/remove is a
  table edit, not a kernel relaunch.
* **Capacity math (70B-class, 80 layers, 8 KV heads, d=128):** KV/token = 2×80×8×128×2 B
  = 320 KB (BF16) → 160 KB (FP8) → 80 KB (INT4). 256 GB HBM holds ≈ **12 sequences at
  128K context in FP8 KV** (≈ 24 in INT4; ≈ 780 at 2K context) `[THEORETICAL]` —
  long-context serving is capacity-bound, which is exactly what KV compression + paging
  buy. SLC (32 MB partition) holds the newest 16-token pages of ≈ 16–25 active decode
  sequences (INT4/INT8 KV), so those KV reads never touch HBM; weights still stream from
  HBM every step (true zero-HBM decode requires weights to fit on-package, i.e.
  ≤ ~3B-class models at FP8) `[ESTIMATED]`.

> **WHY:** Long-context + large-batch inference is KV-dominated: at 128K context KV
> exceeds weights by 5–20×. Hardware paging/compression/prefix-sharing converts that
> liability into a managed, mostly-on-chip structure.
> **TRADE-OFF:** The KV engine is a fixed-function bet on paged-attention-style serving;
> a future architecture that abandons KV (e.g., perfect linear attention) strands it.
> Mitigation: its DMA/page-table machinery is reusable as a general gather engine.
> **BOTTLENECK:** Page-table walk latency on prefix-cache *misses* with long page lists;
> mitigated by SLC-resident page tables and 16-page prefetch `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** 2–4× sequence capacity vs naive BF16 contiguous KV; near-zero
> KV HBM traffic for hot decode batches; prefix-hit prefill at SRAM speed
> `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Paged-KV DMA `[PRACTICAL]` (software versions proven);
> hardware page tables + content-hash prefix sharing at 64K-sequence scale is new
> `[RESEARCH]`.

---

# PART IV — INTERCONNECT, CHIPLET, ISA

---

## 14. NEXUS NoC (on-chip)

### 14.1 Topology selection

Candidates scored against §1.4 framework (BW, latency, area, power, scalability):

| Topology | Verdict for NEXUS |
|---|---|
| Ring | Cheap, but BW collapses at > 8 nodes and latency grows linearly — rejected for chiplet mesh |
| 2D mesh | Good area/latency balance; diameter grows √n — **selected within chiplets** |
| Torus | Lower diameter but wrap-around wiring is costly at chiplet scale — rejected |
| Fat-tree | Excellent bisection, but router count/area ~ n log n and poor physical layout fit — **selected at package level in folded form (IO-die switch)** |
| Crossbar | Optimal for ≤ 16 ports — used inside IO die between chiplet links/MC/NXL |

**Result — hierarchical NoC:**
1. **Chiplet level:** 4×4 2D mesh per compute chiplet (16 nodes: 8 NCC + 4 L2 super-slices
   + 2 UCIe bridges + DMA/scheduler + spare). Flit: 256 B, wormhole, credit-based,
   3 virtual channels (request/response/bulk-DMA) — deadlock-free by VC ordering.
2. **Package level:** IO-die central switch — radix-24 crossbar (4 chiplets × 2 ports,
   8 MC, 4 NXL groups, SLC, collective engine, PCIe/CXL). One hop between any two
   endpoints; the switch is the package's "fat tree root" without the wiring cost.

### 14.2 Congestion, hotspots, deadlock

* **Adaptive XY routing** with congestion-aware detour (2-hop lookahead via neighbor
  credit counters) on the mesh.
* **Hotspot control:** HBM/MC ports are natural hotspots; channel hashing (§11.2) spreads
  them, and the Global Scheduler rate-limits per-NCC DMA issue credits so no NCC can
  monopolize an MC port (§18).
* **Deadlock freedom:** proved by construction — strict VC separation of protocol
  classes (request vs response), no cyclic dependencies across the chiplet↔IO boundary
  (responses always use dedicated VCs), verified formally (§25).
* **QoS:** 4 traffic classes (control > collective > DMA-bulk > prefetch) with weighted
  fair arbitration — collectives never starve behind prefetch noise.

### 14.3 Bandwidth sizing

Mesh links: 512 B/cycle @ 1.7 GHz ≈ 870 GB/s/link `[THEORETICAL]`; bisection of the 4×4
mesh ≈ 4 links ≈ 3.5 TB/s per chiplet — ≥ 1.4× the chiplet's HBM demand (2.46 TB/s) so
the mesh is never the bottleneck for memory traffic `[THEORETICAL]`.

> **WHY:** A hierarchical NoC matches the physical hierarchy (chiplet mesh + IO crossbar):
> minimal wiring, one-hop package crossings, and provable deadlock freedom.
> **TRADE-OFF:** The IO-die crossbar is a single scaling point — beyond 4 compute
> chiplets it must grow radix (X2 redesign, §30); mesh diameter is fine only up to
> ~16 nodes/chiplet.
> **BOTTLENECK:** UCIe bridge ports on the mesh edge: bulk DMA from all 8 NCCs converges
> on 2 bridges; credit shaping (§18) is required to avoid bursty saturation
> `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** NoC overhead < 4% of package power and < 5% of chiplet area
> `[ESTIMATED]` while sustaining ≥ 90% of HBM BW under mixed traffic `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` — mesh + crossbar are mature; formal
> deadlock proof is standard practice.

---

## 15. NEXUS Inter-Connect (multi-chip)

### 15.1 NEXUS Link (NXL) — scale-up

* **Physical:** 64 lanes × 224 Gbps PAM4 SerDes (IO die, N6) = 14.34 Tb/s raw =
  **1.8 TB/s bidirectional aggregate** per package; ≈ 1.6 TB/s effective after FEC/flit
  overhead `[ESTIMATED]`.
* **Protocol:** load/store memory semantics over flits (remote HBM reads/writes, atomics),
  plus **collective-verb channels** (§15.4). Credit-based flow control; per-lane CRC +
  retry; lane repair (2 spare lanes).
* **Direct GPU-style peer access:** any package can map any other's HBM (flat address
  space across the scale-up domain, runtime-managed).

### 15.2 Scale-up topologies

| Scale | Topology | Per-package effective scale-up BW | Notes |
|---|---|---|---|
| 2–8 packages (tray) | Direct connect, retimer board, full mesh for 8 | ~225 GB/s per peer pair; 1.6 TB/s aggregate | NVL-class tray |
| 64 packages (rack) | 2-tier: tray switches + rack switches (NXL switch ASIC = IO-die derivative) | ≈ 800 GB/s sustained per package `[ESTIMATED]` | tensor/expert parallel domain |
| 256+ | 3-tier + optical NXL option | ≈ 400–600 GB/s `[ESTIMATED]` | `[RESEARCH]`, §30 |

### 15.3 Scale-out

* 2× 800GbE MACs on the IO die (RoCEv2 / UEC-conformant), RDMA verbs, direct
  HBM↔NIC DMA (GPUDirect-class); used for data parallelism and pipeline parallelism
  across racks.
* PCIe Gen6 x16 + CXL 3.1: host attach, memory expansion (CXL.mem for KV overflow
  `[HYPOTHESIS]`), multi-host sharing.

### 15.4 Collective Engine (communication as a first-class citizen)

Hardware engines in the IO die, invoked by single ISA instructions (§17):

| Collective | Mechanism |
|---|---|
| AllReduce | Recursive-halving/doubling over NXL; **in-network partial-sum reduction** in switch ports (SHARP-class) for rack scale; gradient compression (§8.3) applied on the wire |
| AllGather / ReduceScatter | Ring or recursive-vector variants; SLC used as staging to overlap with compute |
| Broadcast | Binomial tree |
| All-to-All | MoE-optimized: token lists from the Router Unit (§7) drive direct scatter; combine weighted-sum done in-network |
| Barriers / flags | Hardware barrier network across the scale-up domain (epoch-safe, §18) |

Collectives run on **independent DMA engines** — compute never blocks on communication;
the Global Scheduler overlaps them with the next layer's compute (§18.4).

### 15.5 Parallelism-mapping guidance (contract with §16)

* Tensor Parallelism: inside a tray (needs ≤ 250 GB/s per pair at frontier sizes) ✔
* Expert Parallelism: tray → rack (all-to-all heavy) ✔ with collective engine
* Pipeline Parallelism: rack → scale-out (point-to-point, latency-tolerant) ✔
* Data Parallelism: scale-out Ethernet, gradient AllReduce with in-network reduction ✔

> **WHY:** Frontier models don't fit in one package; collective communication cost is
> the dominant scaling tax. Dedicated hardware collectives + in-network reduction remove
> CPU involvement and cut all-reduce latency ~2× vs software-over-NIC `[ESTIMATED]`.
> **TRADE-OFF:** 64 SerDes lanes consume ~30 mm² and ~80–100 W `[ESTIMATED]`; in-network
> reduction complicates switch firmware and failure semantics (a dead switch port must
> fall back to endpoint reduction cleanly).
> **BOTTLENECK:** At 64+ packages, all-to-all (MoE) and all-reduce contend for the same
> NXL bandwidth; QoS partitioning (§14.2 classes) and schedule-aware interleaving are
> required `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** ≥ 85% AllReduce bus efficiency at 8 packages, ≥ 70% at 64
> `[ESTIMATED]`; MoE all-to-all overlapped to < 5% exposed time `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** SerDes/protocol `[PRACTICAL]` (224G is shipping
> industry); in-network reduction + failure semantics `[RESEARCH]`.

---

## 16. Chiplet Architecture & Scaling

### 16.1 Chiplet decomposition (X1)

| Chiplet | Process | Die size `[ESTIMATED]` | Contents |
|---|---|---|---|
| Compute ×4 | N3E | ~265 mm² | 8 NCC, 24 MB L2, mesh, UCIe device PHY |
| IO ×1 | N6 | ~380 mm² | MC/PHY, SLC, NXL SerDes, switch, scheduler, PMU, PCIe/CXL/Eth |
| HBM ×8 | DRAM process | (3D stacks) | 8-Hi 32 GB each |

* **Attach:** compute↔IO via UCIe 2.0-class advanced package (512 lanes @ 64 GT/s per
  chiplet = 4.1 TB/s raw, ~3.6 TB/s effective `[ESTIMATED]`), ~40 µm pitch, ~20 mm
  beachfront per chiplet edge.
* **Package:** bridge-embedded organic (CoWoS-L-class), ~2700 mm², liquid-cooled lid.

### 16.2 SKU scaling with the same chiplets

```
1 package  (X1-S):  1× package, 8 HBM, air-cooled 900 W SKU (2 chiplets fused-off)
4 packages (X1-Q):  tray, tensor-parallel domain
8 packages (X1-8):  full-mesh tray (standard training node)
64 packages:        rack with NXL switches (frontier training)
256+:               multi-rack, NXL/Ethernet hybrid [RESEARCH]
```

### 16.3 Scaling efficiency — no linear-scaling claims

Modeled AllReduce-based data-parallel efficiency (ring + in-network reduction model):

| Packages | Modeled comm overhead share of step | Modeled scaling efficiency |
|---|---|---|
| 8 | ~4% | ~96% `[ESTIMATED]` |
| 64 | ~12% | ~88% `[ESTIMATED]` |
| 256 | ~22% | ~78% `[ESTIMATED]` |

Degradation sources: NXL hop count, all-to-all contention, gradient-sync stragglers,
and pipeline bubbles. **NEXUS explicitly does not claim linear scaling**; the roadmap
attacks the terms above (optical NXL, sparse communication §9.3, async pipeline
schedules) `[RESEARCH]`.

### 16.4 Synchronization & failure domain

* Package = failure domain. A dead chiplet disables its 8 NCCs; the runtime re-maps
  tasks (NCC-granular redundancy: critical control tasks duplicated) `[HYPOTHESIS]`.
* Cross-package barrier epochs survive single-link failure via lane repair + route
  recomputation; collective engine state is checkpointed in SLC.

> **WHY:** Chiplets buy yield (~3× vs monolithic at this silicon volume `[ESTIMATED]`),
> process-per-function optimization, and incremental SKUs from one die design.
> **TRADE-OFF:** NUMA effects, ~4–8% inter-die tax `[ESTIMATED]`, complex KGD test, and
> a single IO die as package SPOF (mitigated by redundancy, not eliminated).
> **BOTTLENECK:** IO die reticle/area ceiling: 8 MC + 64 SerDes + switch + 48 MB SLC is
> already ~380 mm² on N6 — X2 must split the IO function (§30).
> **EXPECTED BENEFIT:** > 60% KGD-yield-driven cost advantage; 1→64 scaling with
> ≥ 88% efficiency `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** UCIe integration `[PRACTICAL]`; multi-chiplet debug and
> failure semantics `[RESEARCH]`.

---

## 17. NEXUS ISA (v1)

### 17.1 Design principles

1. **Descriptor-driven CISC for data movement & MMA** (one instruction = one tiled op),
   **RISC for control** — the scalar core is the only PC-bearing engine.
2. **Explicit asynchrony:** every memory/tensor/collective instruction is async;
   ordering via *async groups* and *barriers*, never implicit.
3. **Compiler-first:** the ISA is the compiler's target, not a human's; hand-written
   assembly exists for bring-up and is fully supported but not ergonomic (NKL, §19.7,
   is the human layer).
4. **Forward-compatible encoding:** 64-bit fixed instructions, 8 register classes,
   large opcode space reserved for X2.

**Normative encoding:** the formal bit-level encoding, opcode map, TD64 layout, and the
async-group memory model (rules M1–M8) are defined in [`isa/nexus_isa_v1.md`](../isa/nexus_isa_v1.md),
which is normative over this section where the two differ.

### 17.2 Instruction groups

| Group | Examples | Notes |
|---|---|---|
| Scalar | `add, and, br, call, ld.desc, mk.td64` | RISC core; builds TD64 descriptors |
| Vector | `v.fma, v.red.sum, v.softmax.part, v.rope, v.qnt, v.perm` | 1024-lane, predicated |
| Matrix/Tensor | `mma.desc, mma.group (grouped GEMM), mma.sparse` | async; accumulator operands |
| Attention | `attn.fwd (fused FA tile), attn.mask.cfg` | §6 engine verbs |
| Memory | `ld, st, gather, scatter, prefetch` | L1 path |
| DMA | `dma.copy (TD64→scratch), dma.gather.kv` | async copy engines |
| Synchronization | `bar.arrive, bar.wait, grp.commit, grp.wait, fence` | async-group model |
| Collective | `col.allreduce, col.alltoall, col.bcast, col.barrier` | IO-die engines, §15.4 |
| Quantization | `qnt.scale, qnt.pack, qnt.dequant` | §8 datapath |
| Compression | `cmp.line, exp.line` | §8.3 |
| MoE | `moe.topk, moe.permute, moe.scatter` | §7 engine verbs |
| Control/system | `csrr, wfi.task, prof.cnt` | CSRs, counters |

### 17.3 Example: one GEMM tile iteration (compiled output, annotated)

```asm
; C[128,128] += A[128,512] * B[512,128], BF16 in, FP32 acc, double-buffered
mk.td64  t0, [a_ptr], fmt=bf16, M=128, K=512, bankmap=BM3   ; build A descriptor
mk.td64  t1, [b_ptr], fmt=bf16, K=512, N=128, bankmap=BM7   ; build B descriptor
dma.copy g0, t0 -> scr[buf^1]        ; async group g0: A tile to scratch bank-set 1
dma.copy g0, t1 -> scr[buf^1+64]     ; B tile, conflict-free bank set
grp.commit g0
grp.wait   g0, then=bar7             ; barrier 7 releases the MMA
mma.desc   t2(acc3), scr[buf^1], fmt_acc=fp32   ; async MMA into accumulator 3
v.fma.epi  acc3, scale=1.0, act=none            ; epilogue hook (optional)
grp.commit g1 ; ... grp.wait g1 precedes storeback ; pipelined with next iteration
```

### 17.4 Registers & state

* Scalar: 32× 64-bit GPR + 8 TD64 descriptor regs + PC/CSR.
* Vector: 256 KB RF addressed as 64 vector regs × 4 KB.
* Accumulator: 64× 128×128×FP32 tiles, named `acc0..acc63`, visible only to MMA/attention
  epilogues.
* No architectural warps/threads: **task state** (8 tasks/NCC) is the scheduling unit;
  context = descriptor regs + async-group counters + barrier state (small → fast
  task switch, < 32 cycles `[THEORETICAL]`).

> **WHY:** An async, descriptor-driven ISA is what lets one scalar core orchestrate
> TB/s-class data movement and PFLOPS-class MMA with ~zero instruction overhead — the
> SIMT alternative would spend 10–20% of energy on instruction supply `[ESTIMATED]`.
> **TRADE-OFF:** The ISA is hostile to hand-coding and to porting existing GPU kernel
> corpora; the ecosystem must come through the compiler and NKL (§19.7). Binary
> compatibility is per-generation (v1 → v2 guaranteed only at NKL/compiler level).
> **BOTTLENECK:** Descriptor construction cost for highly dynamic shapes (MoE group
> lists rebuilt per step); mitigated by `mma.group` hardware list walker and cached
> descriptor templates `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** Instruction supply < 1% of NCC power `[ESTIMATED]`; single-issue
> scalar core sustains full TE+DMA utilization (verified in simulator, §23).
> **IMPLEMENTATION DIFFICULTY:** Encoding/semantics `[PRACTICAL]`; the async-group
> memory-consistency model must be defined rigorously (a formal spec deliverable,
> §25) `[RESEARCH]`.

---

# PART V — SCHEDULING, COMPILER, RUNTIME, FRAMEWORKS

---

## 18. NEXUS Scheduler (hardware)

### 18.1 Two-level design

**Level 1 — Global Scheduler (IO die).** Owns the package-wide view:
* Inputs: task DAGs from the Command Processor (nodes = tasks with TD64-derived resource
  footprints: NCC count, SRAM bytes, accumulator tiles, engine mask, expected duration
  class).
* **Resource-aware admission:** a task is dispatched only if its footprint fits the
  currently free resources of the target NCC set — over-subscription is impossible by
  construction (no thrash, no livelock).
* **Data-affinity placement:** tasks placed on the chiplet owning their data's HBM home
  channels (§10.3); cross-chiplet tasks pay an explicit cost term in the placement
  objective.
* **Priority & fairness:** 8 priority classes; workload-level quotas for multi-tenant
  (MIG-style partitioning: an NCC set + SLC partition + HBM slice = an isolated
  instance `[HYPOTHESIS]`).
* **Collective orchestration:** schedules `col.*` operations on the Collective Engine
  and overlaps them with compute tasks (dependency-aware, §15.4).

**Level 2 — NCC Task Scheduler (per NCC).** Owns the local view:
* 8 task slots, scoreboard tracking async groups, barriers, accumulator tiles, SRAM
  bank-set occupancy.
* Issues scalar instructions in-order from the selected task; switches tasks on
  `grp.wait` stalls (< 32 cycles) — latency hiding by task multiplexing, not warps.
* Enforces the bank-affine contract: rejects (traps) any DMA/MMA whose descriptor
  bankmap collides with an in-flight group — a hardware backstop for compiler bugs.

### 18.2 Dependency tracking

* Edges are expressed as **barrier objects** (64-bit counters) allocated by the runtime;
  `bar.arrive`/`bar.wait` are the only ordering primitives. The Global Scheduler builds
  the DAG from them at graph-submit time (static analysis of captured graphs, §20.3).
* Memory dependencies within a task are handled by async-group ordering; across tasks by
  fences + barriers. The formal consistency model is a spec deliverable (§17.4, §25).

### 18.3 What the scheduler knows (telemetry)

Per-NCC: task queue depth, SRAM free banks, accumulator free tiles, DMA credits.
Per-chiplet: L2 miss rate, mesh link utilization. Per-package: HBM bank-group
utilization, SLC occupancy, NXL credit pools. All counter-driven (no probing), all
visible to the profiler (§20.6).

### 18.4 Scheduling objectives (in priority order)

1. Keep TEs busy on the critical-path task (longest remaining work first among ready).
2. Overlap DMA with MMA (≥ 1 stage of pipeline always primed).
3. Overlap collectives with compute.
4. Minimize cross-chiplet traffic.
5. Balance thermals (spread duty cycle across chiplets; §21 PMU feedback).

> **WHY:** Utilization is a scheduling problem, not a hardware peak problem; a
> resource-aware, footprint-provable scheduler is what converts peak specs into
> sustained throughput — and makes multi-tenancy safe.
> **TRADE-OFF:** Hardware scheduling adds fixed-function complexity and a firmware
> surface (scheduler microcode updates); a wrong placement decision is costlier than a
> software scheduler's because it's harder to patch. Mitigation: policies live in
> updatable firmware, datapaths in RTL.
> **BOTTLENECK:** DAG analysis at submit time: a 100K-task graph must be placed in
> < 1 ms to avoid launch latency `[HYPOTHESIS]` — requires O(edges) linear passes and
> precomputed task templates.
> **EXPECTED BENEFIT:** ≥ 85% TE utilization on captured inference graphs and ≥ 65%
> MFU on training `[ESTIMATED]`; tail-latency control under multi-tenant load.
> **IMPLEMENTATION DIFFICULTY:** Mechanisms `[PRACTICAL]`; optimal placement is
> NP-hard — heuristics + autotuning, quality `[RESEARCH]`.

---

## 19. NEXUS Compiler

### 19.1 Stack

```
PyTorch (torch.compile) / JAX (StableHLO) / ONNX          NKL kernel DSL (§19.7)
        │  dynamo/AOT capture                                    │
        ▼                                                        ▼
   nexus.graph dialect (MLIR)  ◄──────────────────────  nexus.kernel dialect
        │
   Graph passes: const-fold, layout, fusion (§19.4), precision assignment (§19.5)
        ▼
   nexus.tensor dialect (tiled, SRAM-allocated)
        │
   Tiling & dataflow selection (§19.3), memory planning (§19.6), software pipelining
        ▼
   nexus.flow dialect (async groups, barriers, DMA stages)
        │
   Instruction selection → NEXUS ISA (§17) → assembler → task binaries + TD64 tables
        ▼
   Autotuner feedback loop (§19.8) ← simulator/silicon profiling
```

Built on **LLVM + MLIR**; the three dialects above are the NEXUS-specific surface.

### 19.2 Operator fusion (the highest-value pass)

Fusion groups (all implemented as graph rewrites with cost models):
* GEMM + bias + activation (GELU/SiLU) + residual add → MMA epilogue snippet.
* QKV merge; gate/up merge (SwiGLU); attention fully fused (§6); norm+scale fused into
  preceding epilogue where numerics allow.
* **Fission** when a fused tile would exceed SRAM footprint or accumulator capacity —
  the cost model uses the same footprint calculus as the scheduler (§18), so compiled
  footprints are admission-correct by construction.

### 19.3 Tiling & dataflow selection

Search space: tile sizes {64,128,256}³ × dataflow {weight/output/activation-stationary,
streaming} × pipeline depth {2,3,4} × bank maps. The compiler picks per-kernel via
analytic roofline model + cached autotuning results (§19.8). This is the §3.6 contract
implemented.

### 19.4 Memory planning

* Liveness-based SRAM buffer allocation with **in-place reuse** (buffers share banks
  when lifetimes don't overlap); bank-set assignment solves a small ILP per kernel
  (≤ ms compile time).
* HBM workspace allocation is global across the graph (planner owns a scratch pool);
  activation recomputation vs materialization decided per edge by traffic cost model
  (§19.6 training mode).

### 19.5 Precision assignment (DPE integration, §8)

Pass inputs: per-tensor statistics digests (calibration run or live DPE telemetry),
user accuracy policy, mode (train/infer). Output: per-tensor format + scale granularity
+ accumulation precision, inserted as `qnt.*` ops. Conservative defaults: optimizer
states/master weights FP32; attention softmax FP32; reductions FP32 unless proven safe.

### 19.6 Training-specific passes

* Recomputation selection (selective activation checkpointing by traffic model).
* Gradient-accumulation placement (in-accumulator when tiles persist, else HBM atomic
  reduce via L2).
* Communication scheduling: collective placement + overlap hints emitted into
  nexus.flow for the Global Scheduler.

### 19.7 NKL — NEXUS Kernel Language

Python-embedded DSL (Triton-class ergonomics, NEXUS semantics):

```python
import nexus

@nexus.kernel
def fused_mlp(x: nexus.tensor["M,K", "bf16"],        # HBM tensor
              w_gate: nexus.tensor["K,N", "fp8e4m3"],
              w_up:   nexus.tensor["K,N", "fp8e4m3"]) -> nexus.tensor["M,N", "bf16"]:
    xt = nexus.shared.tile(x, BM=128, BK=128)          # scratch tile, bank-affine
    g  = nexus.mma(xt, w_gate, acc="fp32")             # async MMA, acc tile
    u  = nexus.mma(xt, w_up,   acc="fp32")             # reuses x tile (1 load, 2 MMAs)
    y  = nexus.silu(g) * u                             # vector epilogue, on-chip
    return y.to("bf16")                                # storeback via async DMA
```

* Block-pointer + explicit `nexus.shared` / `nexus.async_copy` / `nexus.mma` primitives
  mirror the ISA 1:1; the compiler fills pipeline stages unless the user overrides.
* Escape hatches: inline NEXUS asm blocks; `nexus.attention` intrinsic invokes the
  Attention Engine directly.

### 19.8 Autotuner

Candidate generation (§19.3 space) → fast analytic filter → top-k measured on device
(or cycle-approx simulator in pre-silicon) → cached per (op, shape, precision) key.
Target: < 30 s tuning for a new LLM architecture at first sight `[HYPOTHESIS]`.

> **WHY:** On NHE hardware, 80% of attainable performance is compiler-determined
> (fusion, tiling, SRAM allocation, pipelining). The compiler *is* the product as much
> as the silicon.
> **TRADE-OFF:** Compile times (ILP bank assignment, autotuning) are heavier than for
> GPU backends; mitigated by graph-level caching and ahead-of-time serving compilation.
> **BOTTLENECK:** Software pipelining quality across 3 engine types + 2 DMA paths —
> the single hardest compiler problem in the program; poor pipelining directly wastes
> the TE (§3 bottleneck note).
> **EXPECTED BENEFIT:** ≥ 90% of hand-tuned-kernel performance on standard ops
> `[ESTIMATED]`; zero hand kernels needed to reach §26 targets `[HYPOTHESIS]`.
> **IMPLEMENTATION DIFFICULTY:** MLIR plumbing `[PRACTICAL]`; fusion+SRAM+pipelining
> quality at GPU-competitive level `[RESEARCH]` — largest software risk (§29 R1).

---

## 20. NEXUS Runtime

### 20.1 Core objects (C ABI sketch)

```c
nxsDevice      dev = nxsInit(0);
nxsStream      s   = nxsStreamCreate(dev, NXS_PRIO_NORMAL);
nxsMem         w   = nxsMalloc(dev, bytes, NXS_MEM_HBM | NXS_MEM_PINNED);
nxsResident    r   = nxsPinResident(dev, w, NXS_RESIDENT_SLC);   // advisory residency
nxsKernelLaunch(s, taskbin, grid, args);        // task binary + TD64 arg table
nxsGraph       g   = nxsGraphCapture(s, ...);  // DAG capture
nxsGraphLaunch(s, g);                           // replay: 1 doorbell, N tasks
nxsEventRecord / nxsStreamWait / nxsCollectiveAllReduce(...);
```

### 20.2 Memory management

* Slab allocator for HBM (sub-allocations < 1 ms), paged pools for KV (§13.5),
  SLC partition API, host-pinned buffers for CXL/PCIe paths.
* Unified VA across packages in a scale-up domain; migration = async DMA + page-table
  update (used by expert placement, §7.3).

### 20.3 Graph execution

Capture → optimize (scheduler pre-placement) → replay with **persistent kernels** for
decode loops: the decode step is one resident graph; per-iteration data (tokens, page
tables) updated via small parameter DMAs — launch overhead < 5 µs/iteration
`[HYPOTHESIS]`.

### 20.4 Serving support (continuous batching)

Runtime exposes the KV engine's sequence table (§13.5) to serving frameworks:
add/remove sequence, attach prefix hash, set priority — without relaunching kernels.
This is the hardware-software contract that makes paged/continuous batching a table
operation.

### 20.5 Multi-device

Collective communicator object (NCCL-class API) over NXL/Ethernet; topology-aware ring
construction; automatic choice of collective algorithm per size (§15.4).

### 20.6 Profiling & counters

Per-engine utilization, SRAM bank conflicts, HBM bank-group efficiency, NoC link
utilization, NXL credit stalls, KV engine hit rates, DPE precision-exception counts —
all exposed through a perf-events API with < 1% overhead `[HYPOTHESIS]`; feeds the
autotuner (§19.8) and roofline dashboards.

> **WHY:** A runtime that exposes graphs, residency, and the KV sequence table as
> first-class objects is what lets vLLM-class serving frameworks exploit the hardware
> without custom forks.
> **TRADE-OFF:** Rich runtime = large ABI surface to keep stable; versioned from day 1.
> **BOTTLENECK:** Graph replay parameter patching must not serialize on the host; solved
> by device-side parameter blocks `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** < 5 µs decode-iteration overhead; serving frameworks port in
> weeks, not quarters `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` — all concepts have shipping precedent;
> scale (64K-sequence tables) is the stretch.

---

## 21. PyTorch Backend (`torch.device("nexus")`)

### 21.1 Integration architecture

```
torch.compile(model, backend="nexus")
   │  TorchDynamo captures FX graph
   ▼
NEXUS backend: FX → nexus.graph MLIR (§19) → task binaries → NEXUS Runtime graphs
Eager mode: aten op dispatch → precompiled op library (covers ~120 core ops)
```

* **Eager** works out-of-the-box via the op library (matmul, linear, conv, attention
  (SDPA), layernorm, rmsnorm, softmax, embedding, rope, einsum, topk, scatter/gather,
  MoE primitives).
* **Compiled mode** is the fast path: whole-graph fusion/precision/tiling (§19).
* Custom ops: register via NKL kernels with `torch.library` bindings.

### 21.2 Feature contract

| PyTorch feature | NEXUS support |
|---|---|
| `torch.matmul / nn.Linear / Conv*` | native (MMA / implicit-GEMM) |
| `F.scaled_dot_product_attention` | maps to Attention Engine (§6), all mask modes |
| Autocast / AMP | maps to DPE precision policies (§8); per-op overrides honored |
| `torch.distributed` (NCCL API) | NEXUS communicator (§20.5) |
| CUDA-Graph-style capture | NEXUS graphs (§20.3), compatible semantics |
| `torch.compile` dynamic shapes | supported via descriptor re-build fast path (§17.4 bottleneck note) |
| Checkpointing / activation recomputation | compiler pass (§19.6) |
| MoE (via torchao/Megatron-style libs) | MoE Engine path (§7) |

### 21.3 Porting goal

A standard HuggingFace Transformer trains/serves with **≤ 1 line changed**
(`.to("nexus")` or `device_map`); Megatron-class parallel training via the distributed
contract. Anything requiring model-code edits is tracked as a backend bug.

> **WHY:** Ecosystem friction decides adoption; PyTorch-first with eager+compiled duality
> is the proven on-ramp.
> **TRADE-OFF:** Maintaining eager op-library parity is a permanent tax (~20 engineers
> ongoing `[ESTIMATED]`); we accept it and lean on compiled mode for performance.
> **BOTTLENECK:** Dynamic-shape recompilation storms in serving; mitigated by shape-bucket
> caching + descriptor templates `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** Day-1 model coverage ≥ 95% of HF top-100 `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` (privateuseone/backend-extension patterns
> exist); the depth of op coverage is effort, not research.

---

# PART VI — IMPLEMENTATION: RTL, SIMULATOR, FPGA, VERIFICATION, MODELS

---

## 22. RTL Architecture

### 22.1 Repository layout (mirrors `nexus/rtl/`)

```
rtl/
├── top/        nexus_pkg (package top), chiplet_top, io_die_top, ncc_top
├── tensor/     te_array (128×128 systolic), te_acc_rf, te_epilogue, te_fmt_cvt,
│               te_sparse_skip, td64_walker (descriptor engine)
├── vector/     ve_lane, ve_reduce, ve_sfu (exp/rcp/tanh), vrf, ve_permute
├── scalar/     s_core (4-wide OoO), s_issue, s_csr, s_bpu
├── scheduler/  ncc_task_sched, global_sched (IO), admission_ctrl, barrier_net
├── cache/      l1_ctrl, l2_slice, l2_dir, slc_ctrl, way_predict
├── sram/       sram32b (banked scratch macro wrapper), bank_arb, bankmap_hw
├── memory/     lsu, coalesce, mmu_dev (device VA), prefetch_eng
├── hbm/        mc_top (×8), sched_fr_fcfs, phy_wrap, ecc_link, scrub
├── noc/        mesh_router (256B flit, 3VC), xbar_io (radix-24), qos_arb
├── dma/        copy_eng, kv_dma, col_dma (collective datapath)
├── attention/  attn_pipe (FA2 datapath), softmax_online, mask_gen, rescale
├── moe/        router_unit, topk_bitonic, perm_xbar, cap_mgr
├── quant/      dpe_stats, qnt_pipe, scale_tbl, cmp_eng (compress/expand)
└── (kv/)       kv_engine lives under memory/ + cache/slc partition logic
```

### 22.2 Conventions

* SystemVerilog-2017, one module per file, parameters for all widths; **no latches,
  no async logic inside clock domains**; all crossings via documented FIFO/handshake
  cells.
* Two clock domains: `clk_core` (1.4–1.7 GHz DVFS, compute chiplets) and `clk_io`
  (1.0 GHz, IO die); SerDes/HBM PHY own domains.
* On-chip interconnect primitive: **NXStream** (valid/credit, 256 B flit, sideband
  descriptor tag) — every engine speaks it; adapters to AXI4 exist only at host-facing
  boundaries.
* Power intent: CPF/UPF per domain; clock-gating coverage target ≥ 85% of flops;
  power-gating islands = NCC (fine) + chiplet quadrant (coarse).
* DFT: full scan, MBIST on all SRAMs, boundary scan, at-speed LBIST on TE array;
  performance counters (§20.6) are RTL, not afterthought.

### 22.3 Scale estimates

≈ 350–450 M gates total package `[ESTIMATED]` (dominated by SRAM control, NoC, PHY
wrappers — MACs are < 5% of gates, reinforcing §1's data-movement thesis).

> **WHY:** A strict convention set + one interconnect primitive keeps 14 RTL
> sub-teams composable and makes formal/coverage closure tractable.
> **TRADE-OFF:** NXStream's 256 B flit is inefficient for tiny control messages
> (padding); a sideband 8 B control channel is added to fix this.
> **BOTTLENECK:** Timing closure on the TE accumulator-rescale path (§6.4) and the
> 1.7 GHz mesh links — the two known critical paths; floorplanning reserves 15%
> slack budget there.
> **EXPECTED BENEFIT:** First-silicon functional success probability maximized by
> convention + §25 program; RTL reuse across SKUs (chiplet parametric).
> **IMPLEMENTATION DIFFICULTY:** Per-block `[PRACTICAL]`; integration at this gate
> count is the standard hard part of any SoC `[PRACTICAL]` but expensive.

---

## 23. NEXUS Architectural Simulator

### 23.1 Purpose & fidelity ladder

| Tier | Model | Speed | Use |
|---|---|---|---|
| T1 analytic | Python roofline/queueing model | instant | §1 sizing loops, what-ifs |
| T2 cycle-approximate | SystemC/Python, per-engine timing models, no pin-accuracy | ~50 KIPS-class | compiler/scheduler development, autotuning pre-silicon |
| T3 cycle-accurate | generated from RTL (simulation), selected blocks | ~100 Hz-class | correlation, sign-off of hot kernels |
| T4 emulation | Palladium/ZeBu-class, full RTL | ~1–5 MHz-class | firmware/runtime bring-up (§25) |

### 23.2 Modeled components

Instruction issue & async groups; TE pipeline incl. fill/drain/skip; vector pipes;
SRAM banks with conflict model; L1/L2/SLC with the real policies; HBM MC (FR-FCFS,
row-buffer, refresh, turnaround); NoC (flit-level, VC, congestion); NXL collectives
(latency/BW model); DPE statistics; **power** (activity-based, CACTI-class SRAM energy
tables + toggle-derived logic energy) and **thermal** (per-chiplet steady-state).

### 23.3 Calibration & honesty protocol

* T2 must correlate with T3 within **±10% on kernel time, ±15% on energy** for the
  benchmark suite before it is trusted for architecture decisions `[HYPOTHESIS]`.
* Every published number carries its tier: `[THEORETICAL]` = T1, `[ESTIMATED]` = T2/T3
  correlated. **No `[MEASURED]` claim exists until silicon.**
* Workload suite (§29) runs nightly on T2; regressions > 3% block merges.

> **WHY:** Architecture mistakes found post-RTL cost 100× those found in simulation;
> the simulator is also the compiler team's only pre-silicon ground truth.
> **TRADE-OFF:** Building 4 tiers is ~15 engineer-years `[ESTIMATED]`; skipping T2 and
> waiting for RTL sim would serialize compiler and hardware teams (worse).
> **BOTTLENECK:** T2 speed vs fidelity on MoE/all-to-all workloads (irregular,
> communication-heavy) — the hardest to model; mitigated by T3 spot-checks.
> **EXPECTED BENEFIT:** All §1 balance decisions re-validated across shape sweeps;
> compiler autotuning live 12+ months before silicon.
> **IMPLEMENTATION DIFFICULTY:** T1/T2 `[PRACTICAL]`; ±10% correlation discipline is
> the stretch goal `[RESEARCH]`.

---

## 24. FPGA Prototype

### 24.1 Scope

* **Target:** largest datacenter FPGA board (Versal Premium VP1902-class or VU19P-class
  dual-FPGA) `[PRACTICAL]`.
* **Instantiated:** 1 full NCC (scalar+vector+TE at reduced 128→64 array if needed),
  1 MB scratch, L1, DMA, sync, task scheduler; HBM replaced by DDR5 model; NoC replaced
  by minimal 2-node link.
* **Clock:** ~250–350 MHz `[ESTIMATED]` → ~1.5–2 TFLOPS BF16 prototype.
* **Not instantiated:** HBM PHY, NXL SerDes, SLC, DPE statistics (stubbed).

### 24.2 Purpose (in priority order)

1. ISA/runtime/compiler bring-up **before silicon** (real task binaries, real driver).
2. Functional validation of the async-group/barrier model under real software.
3. Demo path: run a small LLM (≤ 3B, INT8) end-to-end through PyTorch at ~token/s
   rates `[HYPOTHESIS]` — proves the stack, not the speed.
4. Firmware development for Global Scheduler/Command Processor (soft-core model of IO
   die logic).

> **WHY:** The stack (ISA+compiler+runtime+PyTorch) is the schedule-critical path;
> FPGA gives it real hardware 12–18 months before tape-out.
> **TRADE-OFF:** FPGA RTL diverges from ASIC RTL (SRAMs, clocks, PHYs) — a maintained
> shim layer is required; ~2 engineers permanent `[ESTIMATED]`.
> **BOTTLENECK:** FPGA capacity: even one NCC + scheduler is ~30–40% of a VP1902
> `[ESTIMATED]`; the 128×128 TE may need the 64×64 fallback.
> **EXPECTED BENEFIT:** Software-ready-at-tape-out; architecture bugs in the
> ISA/scheduler found when they're cheap.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` — standard practice, high effort.

---

## 25. Verification

### 25.1 Strategy by layer

| Layer | Method |
|---|---|
| Per-block RTL | UVM constrained-random, coverage-driven (code ≥ 95%, functional ≥ 90% per block plan) |
| TE numerics | Exhaustive FP8/FP4 corner sweeps + bit-exact golden model (softfloat reference) |
| Async model | **Formal**: async-group/barrier consistency model proved on s_core+sync+DMA slice; deadlock-freedom of NoC VCs and barrier net |
| Protocol | VIP: HBM3E, UCIe, PCIe Gen6, CXL 3.1, Ethernet; NXL protocol checker in-house |
| System | Co-sim: T2 simulator vs RTL on same binaries (differential testing); emulation for firmware + full-stack boot |
| Silicon | Bring-up vectors from FPGA phase; DFT LBIST/MBIST; fleet soak with §29 suite |

### 25.2 Priority bug classes (from architecture review)

1. Async-group ordering violations (silent data corruption) — formal + directed random.
2. Bank-affine contract violations (scheduler backstop, §18) — fault-injection into
   compiler output.
3. KV page-table races (add/remove sequence during attention read) — dedicated
   sequence-level testbench.
4. DPE overflow/saturation guard-rail correctness (§8.1) — numerical corner sweeps.
5. Cross-chiplet coherence + NUMA tag errors — system-level random with home-node
   checker.

> **WHY:** Silent numerical corruption is existential for an AI platform (a wrong
> gradient is worse than a crash); the async model is novel surface that demands
> formal proof, not just random testing.
> **TRADE-OFF:** Formal on the async slice bounds state space to ≤ 3 tasks/2 engines
> instances — completeness claims are scoped accordingly.
> **BOTTLENECK:** Coverage closure on MoE/attention corner interactions (irregular
> control × numerics); emulation hours are the schedule constraint.
> **EXPECTED BENEFIT:** First-silicon boot + week-1 PyTorch bring-up; zero
> silent-corruption escapes to customers `[HYPOTHESIS]` (target, not promise).
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` at scale; formal async-model work is
> `[RESEARCH]`-adjacent.

---

## 26. Performance Model & Projections

### 26.1 Model definition

```
Sustained_perf(workload) =
    Peak_compute(precision) × Util_tensor(OI, tiling, fusion)
                          × Util_overlap(comm, launch, ragged)
Effective_BW_demand      = Traffic(workload, precision, compression, SRAM_hit_rate)
Check: Effective_BW_demand ≤ 0.9 × BW_effective(HBM)  else memory-bound → recompute
       with BW × OI term (roofline §1.2)
```

Utilization sub-models are calibrated on T2 simulator (§23), not asserted.

### 26.2 Projections — training (per package, `[ESTIMATED]` unless noted)

| Workload | Metric | Projection | Basis |
|---|---|---|---|
| Dense LLM 70B, BF16+FP8 mixed, 8K ctx | MFU | 52–58% | fusion + overlap model; `[ESTIMATED]` |
| → effective throughput | TFLOPS | 930–1030 (BF16-equiv) | MFU × 1.78 PF `[THEORETICAL]`×`[ESTIMATED]` |
| MoE 400B (37B active), FP8, EP=8 | step time vs dense-equiv | 1.2–1.4× per active param | §7 overhead model `[ESTIMATED]` |
| ViT-L / Diffusion UNet mix | MFU | 45–55% | attention+conv mix `[ESTIMATED]` |

### 26.3 Projections — inference (per package)

Decode tokens/s ceiling = Effective_BW / bytes-per-token (weights + KV miss):

| Scenario | Bytes/token | Ceiling `[THEORETICAL]` | Realistic `[ESTIMATED]` |
|---|---|---|---|
| 70B dense, FP8 weights + FP8 KV, batch=1, 8K ctx | ~70 GB + 1.3 GB | ~138 tok/s | 105–120 tok/s |
| 70B dense, FP4 weights + FP8 KV, batch=1 | ~35 GB + 1.3 GB | ~270 tok/s | 200–240 tok/s |
| 70B dense, FP8, batch=128, 8K ctx | ~242 GB/step | ~5.2 K tok/s aggregate (BW-bound) | 5.2–6.5 K tok/s aggregate (with KV compression) |
| 70B, 128K ctx, FP8 weights + INT4 KV, batch=16 | KV ≈ 10.7 GB/seq | KV-BW bound | 0.65–0.85 K tok/s aggregate `[ESTIMATED]` |

Prefill: 70B at 8K tokens ≈ 2×70e9×8192 ≈ 1.15 PFLOP → ≈ 1.2–1.4 s at 55% MFU
`[ESTIMATED]`.

### 26.4 Scaling (data parallel, §16.3 numbers carry over)

8 packages: ~7.5–8.3 PF effective BF16-equiv on dense LLM `[ESTIMATED]`; 64 packages:
~55–60 PF `[ESTIMATED]` (88% efficiency). **Explicitly not linear.**

### 26.5 What is NOT claimed

No `[MEASURED]` results exist. All comparisons with shipping competitor products in
this document are direction-only and `[ESTIMATED]` from public specs; head-to-head
claims await §29 benchmarks on T2+ hardware.

> **WHY:** Separating theoretical/estimated/measured is the only way the roadmap can
> trust its own numbers and avoid the marketing-feedback loop that produces unfeedable
> MAC arrays.
> **TRADE-OFF:** Projections carry ±15–25% uncertainty `[ESTIMATED]`; commitments to
> customers must wait for T2-correlated results.
> **BOTTLENECK:** The utilization sub-models (fusion quality, overlap efficiency) —
> they are where the ±20% lives; all other terms are arithmetic.
> **EXPECTED BENEFIT:** Every §30 roadmap decision is made against a falsifiable model.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]` — modeling is standard; discipline is
> the hard part.

---

# PART VII — POWER, AREA, RISKS, ROADMAP

---

## 27. Power Architecture & Power Model

### 27.1 Budget (1200 W TDP, liquid-cooled; all `[ESTIMATED]`)

| Block | Power at target mix | Notes |
|---|---|---|
| Tensor Engines (32×) | ~330 W | 0.45 pJ/MAC avg (gated); 400 W at 100% BF16 peak |
| Vector + Scalar + special engines | ~70 W | SFU/permute included |
| Local SRAM + L2 (compute chiplets) | ~150 W | access-dominated, drowsy idle ways |
| SLC + IO-die logic | ~50 W | |
| HBM PHY + MC | ~200 W | at ~75% avg utilization (§11.3); 275 W at 100% |
| HBM DRAM core (stacks) | ~120 W | 8 stacks, spec-class |
| NoC (mesh + IO switch) | ~60 W | |
| NXL SerDes + Eth + PCIe | ~100 W | 64× 224G ≈ 80 W at full duty |
| PMU/PLL/DFT/control/misc | ~40 W | |
| Thermal/aging margin | ~80 W | guard band |
| **Total** | **~1200 W** | |

Perf/W headline: **≈ 1.49 TFLOPS/W BF16 dense (boost, theoretical peak/TDP)**
`[THEORETICAL]`; **≈ 1.1–1.3 TFLOPS/W sustained on LLM training mix** `[ESTIMATED]`
— perf/W, not peak FLOPS, is the figure of merit this budget optimizes.

### 27.2 Power-management mechanisms

* **Clock gating:** hierarchical, ≥ 85% flop coverage; idle NCCs gate to ~leakage only.
* **Power gating:** NCC-granular islands; cold chiplet quadrants in retention.
* **DVFS:** 4 operating points per chiplet (1.7/1.55/1.4/1.0 GHz); workload-aware
  selection by PMU from scheduler telemetry (TE utilization + HBM queue depth).
* **Thermal throttling:** per-chiplet junction sensors; throttle order = clock point
  step-down → DMA rate-limit (protects HBM) → task admission pause. Liquid inlet
  45 °C design point, T_j max 105 °C.
* **HBM stack gating** (§11.2) and **NXL lane shutdown** (×8 lane groups) at low duty.
* **Voltage optimization:** per-chiplet AVS (adaptive voltage) with post-bond fuse +
  runtime trim; SRAM drowsy modes (§12.2).

> **WHY:** At 1200 W, every pJ/flop is ~1.8 kW-scale money in a 64-package rack;
> data-movement energy (SRAM/HBM/links ≈ 55% of budget) is the addressable target, not
> MAC energy alone.
> **TRADE-OFF:** NCC-granular power islands add ~2% area (switches, isolation) and
> complicate floorplanning; accepted.
> **BOTTLENECK:** Power delivery network droop during synchronized MMA bursts across
> 32 TEs — decap budget + staggered group-commit in the scheduler (§18) mitigate
> `[HYPOTHESIS]`.
> **EXPECTED BENEFIT:** ≥ 1.1 TFLOPS/W sustained training perf/W `[ESTIMATED]`,
> competitive with or better than current flagship parts per public specs
> `[ESTIMATED]`.
> **IMPLEMENTATION DIFFICULTY:** Mechanisms `[PRACTICAL]`; droop-aware scheduling is
> `[RESEARCH]`-adjacent.

---

## 28. Area Model

### 28.1 Compute chiplet (N3E, ~265 mm², `[ESTIMATED]`)

| Block | mm² | Method |
|---|---|---|
| 8× Tensor Engine (array+acc RF+fmt cvt+sparse) | ~26 | MAC ~6 µm², acc RF 1 MB @ 0.55 mm²/MB |
| 8× Vector Engine + 256 KB RF | ~22 | RF flop-based ~0.5 µm²/bit |
| 8× Scalar core + cluster control | ~14 | |
| Local SRAM 24 MB (incl. L1 partition) | ~13 | 0.55 mm²/MB effective |
| L2 24 MB + directory | ~16 | |
| Mesh NoC + UCIe device PHY (512 lanes) | ~28 | PHY ~0.04 mm²/lane-class |
| DMA/sync/quant/sparse/attention shared | ~12 | |
| PMU/PLL/DFT/JTAG | ~6 | |
| **Active subtotal** | **~137** | |
| Utilization overhead (power grid, clock, keepout, spare, routing) ×1.94 | ~128 | calibrated to industry AI-die utilization 45–55% |
| **Total** | **~265** | |

### 28.2 IO die (N6, ~380 mm², `[ESTIMATED]`)

SLC 48 MB ~38; 8× HBM PHY+MC ~58; UCIe host PHY ~34; NXL SerDes ~30; switch+collective
~26; Eth/PCIe/CXL ~24; scheduler/CP/PMU/misc ~18; overhead ~152 → **~380 mm²**.

### 28.3 Package totals

Silicon ≈ **1440 mm²** (4×265 + 380); package ≈ 2700 mm² bridge-class; SRAM is ~10% of
silicon; MACs are < 2% of silicon — the area model independently confirms §1's thesis:
**this chip is a data-movement machine with compute attached.**

> **WHY:** An explicit, method-stated area model keeps the SRAM/NoC/PHY budgets honest
> and gives the roadmap (§30) a physical ceiling to plan against.
> **TRADE-OFF:** The ×1.9 utilization factor is the largest uncertainty (±15%); it is
> calibrated against public AI-die teardowns, not our own layouts yet.
> **BOTTLENECK:** IO die is reticle-pressured (~380 mm² on N6 is comfortable, but X2's
> IO split must start now, §30).
> **EXPECTED BENEFIT:** 4-chiplet yield ≈ 60–75% per chiplet `[ESTIMATED]` → viable
> volume manufacturing.
> **IMPLEMENTATION DIFFICULTY:** `[PRACTICAL]`; refine with real floorplans at RTL
> freeze.

---

## 29. Bottleneck Analysis (top risks, ranked)

| # | Risk | Severity | Likelihood | Mitigation | Status |
|---|---|---|---|---|---|
| R1 | Compiler (fusion/SRAM alloc/pipelining) fails to deliver ≥ 90% of hardware | Critical | Medium | MLIR investment from day 0; T2 simulator + autotuner pre-silicon; NKL escape hatch; hand-kernel library as backstop | open |
| R2 | Decode remains HBM-bound despite FP4/KV tricks (model sizes grow faster than BW) | High | High | KV engine + SLC residency + compression; X2 adds HBM4 (§30); batching-first serving guidance | accepted risk |
| R3 | Cross-chiplet hotspot saturates one UCIe link (NUMA-naive workload) | High | Medium | Data-affinity scheduling (§18), fine-grain interleave, profiler alarms | open |
| R4 | Async-group consistency model has a hole → silent corruption | Critical | Low | Formal proof slice (§25), differential T2-vs-RTL testing | open |
| R5 | FP4/INT4 training accuracy not industry-ready at launch | Medium | Medium | FP4 scoped to inference at v1.0; training FP8-first; DPE guard rails | scoped out |
| R6 | 1.7 GHz missed in timing closure (TE rescale path, mesh links) | Medium | Medium | 1.55 GHz fallback point is already the sustained spec (§27); floorplan slack reservation | open |
| R7 | HBM efficiency < 82% on gather-heavy MoE/embedding traffic | Medium | Medium | SLC absorption, hashing, coalescing (§10.4, §11.2); measured on T2 before freeze | open |
| R8 | NXL in-network reduction failure semantics too weak for production | Medium | Medium | Endpoint-reduction fallback mode mandatory in protocol v1 | open |
| R9 | Package/thermal: 1200 W + 8 HBM stacks exceeds socket capability | High | Low | 900 W air SKU defined; liquid direct-to-chip baseline; HBM stack-height trade | open |
| R10 | Ecosystem: no CUDA corpus portability → adoption friction | High | High | PyTorch-first (§21), NKL Triton-class ergonomics (§19.7), ONNX path; no false parity promises | accepted risk |

**Structural bottlenecks by roofline level** (what limits what):
* HBM level → decode throughput, embedding/recsys, KV misses.
* SLC/chiplet-link level → cross-chiplet parallelism granularity.
* L2 level → multi-NCC weight sharing within a chiplet.
* Local SRAM ports → TE utilization ceiling (bank contract).
* Accumulator RF → attention tile size & epilogue overlap.
* NXL level → MoE expert-parallel scale, TP degree > 8.

> **WHY:** Naming the binding constraints explicitly focuses the remaining engineering
> on the 3 risks (R1, R2, R10) that decide the program, not the 30 that don't.
> **TRADE-OFF:** Publishing risks invites scrutiny — accepted; this is an engineering
> document.
> **BOTTLENECK:** (meta) risk R1's mitigation *is* the compiler program; it cannot be
> de-risked by hardware changes after freeze.
> **EXPECTED BENEFIT:** Every risk has an owner-visible mitigation before RTL freeze.
> **IMPLEMENTATION DIFFICULTY:** as tabulated.

---

## 30. ASIC Roadmap

### 30.1 X1 (this specification)

| Milestone | Target (relative) |
|---|---|
| Arch spec freeze (this doc + ISA v1 formal) | T0 |
| T2 simulator correlated; compiler alpha on T2 | T0 + 6 mo |
| RTL feature-complete; FPGA stack bring-up running PyTorch | T0 + 15 mo |
| RTL freeze; emulation + firmware bring-up | T0 + 20 mo |
| Tape-out (N3E compute / N6 IO) | T0 + 24 mo |
| First silicon + bring-up vectors | T0 + 30 mo |
| Sampling / fleet validation with §29 suite | T0 + 34 mo |

### 30.2 X2 (architecture work starts T0 + 12 mo)

* **HBM4** (2048-bit interfaces, ~2× BW per stack → ~19 TB/s class) — re-derive §11
  roofline; BF16 knee moves, so **tensor array grows ~1.8×** to stay balanced (the
  roofline rule, not a marketing race).
* **IO function split** into 2 IO chiplets (relieves §28 bottleneck); SLC ≥ 96 MB.
* NXL 2: 448G-class SerDes or **co-packaged optics option** for rack scale `[RESEARCH]`.
* FP4 training support if R5 resolves; structured-sparsity training tooling.
* ISA v2: backward-compatible superset (binary compat at compiler level guaranteed).

### 30.3 X3 and beyond (direction, `[RESEARCH]`)

* 12+ HBM sites via larger package or base-die 3D stacking; compute chiplet count 6–8.
* Wafer-scale/panel options evaluated only if package interconnect remains the
  bottleneck after X2 `[RESEARCH]`.
* Dataflow-optional microarchitecture experiments (CGRA overlay for attention variants)
  — only if §6's hook mechanism proves insufficient `[RESEARCH]`.
* Processing-in-memory (HBM-PIM collaboration) for embedding/recsys — watch item
  `[RESEARCH]`.

### 30.4 Roadmap discipline

Every generation re-runs §1: census → roofline → balance. No block grows without a
named binding constraint moving. No `[MEASURED]`-free launch claims.

> **WHY:** A chip program dies from scope drift more than from any single technical
> risk; the roofline-disciplined roadmap is the guardrail.
> **TRADE-OFF:** Conservative X1 scope (FP4-inference-only, 8 HBM sites) may trail
> paper specs of competitors at announcement — accepted in exchange for schedule
> credibility.
> **BOTTLENECK:** N3E/N6 capacity allocation and CoWoS-L-class packaging supply are
> external constraints `[INSUFFICIENT DATA]` on dates.
> **EXPECTED BENEFIT:** X1 silicon → volume in ~34 months with a software stack that
> was running PyTorch 18 months before tape-out.
> **IMPLEMENTATION DIFFICULTY:** Program-level `[PRACTICAL]`; X2 HBM4 integration is
> the first truly new territory `[RESEARCH]`.

---

# APPENDICES

## A. Traceability: prompt requirements → spec sections

| Prompt § | Requirement | Covered in |
|---|---|---|
| 1 | Philosophy, roofline | §1 |
| 2 | Overall architecture, host→fabric stack | §2 |
| 3 | Compute cluster, execution-model comparison | §3 |
| 4 | Tensor Engine, formats, GEMM variants | §4 |
| 5 | Dynamic Precision Engine | §8.1 |
| 6 | Transformer Engine / fused attention | §6 |
| 7 | MoE Engine | §7 |
| 8 | Memory hierarchy | §10 |
| 9 | HBM architecture, derived bandwidth | §11 |
| 10 | Massive on-chip SRAM | §12 |
| 11 | KV Cache Engine | §13.5 |
| 12 | Inference engine (prefill/decode/batching) | §3.4, §6.4, §13.5, §20.4, §26.3 |
| 13 | Training engine + collectives | §3.5, §15.4, §19.6 |
| 14 | Interconnect (on-chip + multi-chip) | §14, §15 |
| 15 | NoC topology analysis | §14.1 |
| 16 | Scheduler | §18 |
| 17 | Dataflow selection | §3.6, §19.3 |
| 18 | Sparse Engine | §9 |
| 19 | Compression Engine | §8.3 |
| 20 | Chiplet & scaling | §16 |
| 21 | Power architecture | §27 |
| 22 | Compiler (LLVM+MLIR) | §19 |
| 23 | Kernel language | §19.7 (NKL) |
| 24 | PyTorch backend | §21 |
| 25 | Runtime | §20 |
| 26 | ISA | §17 |
| 27 | Hardware implementation / repo layout | §22 (+ `nexus/rtl/` tree) |
| 28 | Simulator | §23 |
| 29 | Benchmark plan | §26 + benchmark suite below |
| 30 | Performance targets, honest labeling | §26 + legend |
| 31 | Optimization priority | §1.4, §29 |
| 32 | Design goal (hybrid supercomputer-on-chip) | §3.1, §31 below |
| 33 | Output = this specification | entire document |

## B. Benchmark plan (to be executed on T2 simulator → FPGA → silicon)

* **Training:** dense Transformer 7B/70B; MoE 8×8-expert and frontier-class; ViT-L;
  DiT diffusion; scientific FP64 stencil (secondary).
* **Inference:** batch = 1 / 8 / 32 / 128; sequence = 2K / 8K / 32K / 128K / 1M
  (1M only with KV-engine paging + INT4 KV — flagged `[HYPOTHESIS]`).
* **Metrics:** tokens/s, TTFT, TPOT, throughput, achieved TFLOPS/TOPS, MFU, HBM BW
  utilization, SRAM hit rate, NoC utilization, perf/W, scaling efficiency (8/64 pkg).
* **Rule:** results published only with tier labels (§23.3); no `[MEASURED]` until
  silicon.

## C. Glossary (selected)

* **NCC** — NEXUS Compute Cluster (§3). **NHE** — NEXUS Hybrid Execution model (§3.1).
* **TD64** — 64-byte tensor descriptor (§4.5). **NXL** — NEXUS Link scale-up
  interconnect (§15). **DPE** — Dynamic Precision Engine (§8.1). **NKL** — NEXUS Kernel
  Language (§19.7). **SLC** — System Level Cache on IO die (§13.3). **MFU** —
  Model-FLOPs Utilization.

---

*End of NEXUS Architecture Specification v1.0.*
*Every number in this document is labeled; none is measured yet. The simulator (§23),
FPGA prototype (§24), and verification program (§25) exist to convert `[THEORETICAL]`
and `[ESTIMATED]` into `[MEASURED]` — and to kill any feature that fails that test.*
