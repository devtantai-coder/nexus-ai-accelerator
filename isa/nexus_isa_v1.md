# NEXUS ISA v1.0 — Formal Definition

**Status:** v1.0 (formal target for compiler, assembler, simulator, RTL)
**Companion to:** `docs/NEXUS_Architecture_Specification_v1.0.md` §17
**Rule:** where this document and the architecture spec disagree on encoding or
semantics, **this document is normative**.

---

## 1. Design principles

1. **64-bit fixed-length instructions.** No variable-length decode.
2. **Descriptor-driven CISC for data/tensor ops, RISC for control.** One `mma.desc`
   replaces hundreds of address computations.
3. **Explicit asynchrony.** Memory, tensor, DMA, and collective instructions are
   *asynchronous*: they initiate work and return. Ordering is expressed only through
   **async groups** (§6) and **barriers** (§6.4). There are no implicit hazards.
4. **One architectural PC per NCC.** The scalar core is the only instruction stream.
   Vector/tensor/DMA units are operands of scalar instructions, not independent PCs.
5. **Task, not thread.** The unit of scheduling is the *task* (§9); there are no warps,
   no lane-divergence state, no reconvergence stack.

---

## 2. Architectural state

### 2.1 Register classes

| Class | Count | Width | Access | Notes |
|---|---|---|---|---|
| `x0..x31` | 32 | 64-bit | scalar | `x0` hardwired zero; `x1` link; `x2` stack/task-private base |
| `t0..t7` | 8 | 512-bit (TD64) | scalar writes, engines read | tensor descriptors (§5) |
| `v0..v63` | 64 | 4 KB (1024×32b lanes) | vector engine | vector register file |
| `p0..p7` | 8 | 1024-bit | vector engine | lane predicate masks |
| `acc0..acc63` | 64 | 128×128×FP32 tile | tensor/attention engines only | accumulator RF (§spec 4.1) |
| `g0..g15` | 16 | 8-bit counter | sync engine | async-group state (§6.1) |
| `b0..b255` | 256 | 64-bit counter | sync engine | named barriers (§6.4) |
| `f0..f31` | 32 | 64-bit | scalar | FP scalar regs (double) |
| CSRs | — | 64-bit | `csrr/csrw` | §7 |

### 2.2 Task context (what a context switch saves/restores)

`x*`, `t*`, `f*`, `pc`, `g*` counters, task CSR set. Vector RF, accumulator RF, and
SRAM are **not** part of the context — they are statically allocated per task by the
compiler and protected by the scheduler's admission (§spec 18). Context ≤ 1.1 KB →
task switch < 32 cycles `[THEORETICAL]`.

---

## 3. Instruction encoding

All instructions are 64 bits. Bits `[6:0]` = major opcode. Eight formats:

```
R-type (scalar reg-reg):
 63        48 47       32 31    25 24  22 21   17 16   12 11    7 6     0
┌───────────┬───────────┬───────┬──────┬───────┬───────┬────────┬───────┐
│  reserved │  funct16  │ funct7│ funct3│  rs2  │  rs1  │   rd   │ opcode│
└───────────┴───────────┴───────┴──────┴───────┴───────┴────────┴───────┘

I-type (scalar imm / load / branch):
┌───────────────────────┬───────┬───────┬────────┬────────┬───────┐
│        imm32          │ funct3│  rs1  │   rd   │  sub   │ opcode│
│       [63:32]         │[24:22]│[21:17]│ [16:12]│ [11:7] │ [6:0] │
└───────────────────────┴───────┴───────┴────────┴────────┴───────┘

V-type (vector):
┌────────────┬──────────┬──────┬──────┬──────┬──────┬──────┬───────┐
│  f16/fmt   │  imm12   │ vs3  │ vs2  │ vs1  │  vd  │ sub  │ opcode│
│  [63:48]   │ [47:36]  │[35:30]│[29:24]│[23:18]│[17:12]│[11:7]│[6:0]│
└────────────┴──────────┴──────┴──────┴──────┴──────┴──────┴───────┘
  vs*/vd are 6-bit (64 vregs); predicate select in f16[2:0] = p0..p7, 0 = none.

T-type (tensor/attention, descriptor-driven):
┌───────────────────────┬───────┬──────┬──────┬──────┬──────┬───────┐
│       f32 (flags/     │ acc   │  td_b│ td_a │ grp  │ sub  │ opcode│
│       ext opcode)     │ [12:7]│[16:13]│[20:17]│[24:21]│[31:25]│[6:0]│
│       [63:32]         │ 6 bit │ 4 bit│ 4 bit│ 4 bit│ 7 bit│       │
└───────────────────────┴───────┴──────┴──────┴──────┴──────┴───────┘
  acc: target accumulator acc0..acc63; td_a/td_b: descriptor regs t0..t7
  (4-bit field, upper codes reserved); grp: async group g0..g15.
  v1.0 erratum 1: an earlier printing placed sub at [11:7], overlapping
  acc[12:7]; sub is at [31:25] (the funct7 position, matching R-type).

D-type (DMA / copy):
┌───────────────────────┬───────┬──────┬──────┬──────┬──────┬───────┐
│  dst spec (bank-set + │  src  │  td  │ len  │ grp  │ sub  │ opcode│
│  partition) [63:40]   │[39:32]│[31:28]│[27:20]│[24:21]│[11:7]│[6:0]│
└───────────────────────┴───────┴──────┴──────┴──────┴──────┴───────┘

M-type (memory ld/st/gather/scatter):
┌────────────┬──────────┬───────┬──────┬──────┬──────┬───────┐
│   imm20    │  idx reg │  base │  vd  │ size │ sub  │ opcode│
│  [63:44]   │ [43:38]  │[37:32]│[31:26]│[25:22]│[11:7]│[6:0]│
└────────────┴──────────┴───────┴──────┴──────┴──────┴───────┘

Y-type (synchronization):
┌───────────────────────┬──────────┬──────────┬──────┬──────┬───────┐
│       reserved        │  count/  │ barrier  │ grp  │ sub  │ opcode│
│                       │  imm16   │  id      │      │      │       │
│       [63:40]         │ [39:24]  │ [23:12]  │[11:7]│[6:3] │ [2:0] │
└───────────────────────┴──────────┴──────────┴──────┴──────┴───────┘

C-type (collective):
┌───────────────────────┬───────┬──────┬──────┬──────┬──────┬───────┐
│  coll descriptor ptr  │ comm  │ root │  op  │ grp  │ sub  │ opcode│
│  (x-register) [63:40] │[39:32]│[31:24]│[23:16]│[11:7]│[6:3] │[2:0] │
└───────────────────────┴───────┴──────┴──────┴──────┴──────┴───────┘
```

Reserved bits must be written 0; implementations must ignore them on read
(forward compatibility).

---

## 4. Opcode map (major opcode `[6:0]`)

| op | name | fmt | summary |
|---|---|---|---|
| 0x01 | `OP-SC-ALU` | R/I | add/sub/and/or/xor/sll/srl/sra/slt, imm variants |
| 0x02 | `OP-SC-MUL` | R | mul/mulh/div/rem (div is microcoded, non-pipelined) |
| 0x03 | `OP-SC-BR` | I | beq/bne/blt/bge, jal, jalr (imm32 = target offset) |
| 0x04 | `OP-SC-LD` | M/I | ld.{b,h,w,d}, ld.desc (load TD64 from memory into t-reg) |
| 0x05 | `OP-SC-ST` | M/I | st.{b,h,w,d} |
| 0x06 | `OP-SC-MKTD` | I/R | mk.td64: build/patch TD64 field from scalar regs |
| 0x07 | `OP-SC-CSR` | I | csrr/csrw/csrs (imm or x-reg) |
| 0x08 | `OP-SC-SYS` | I | wfi.task, nop, ebreak, fence (sub-field) |
| 0x10 | `OP-V-ALU` | V | v.add/v.sub/v.mul/v.fma/v.min/v.max/v.abs/v.neg |
| 0x11 | `OP-V-CVT` | V | v.cvt.{bf16,fp16,fp8,fp4,int} (width + format convert) |
| 0x12 | `OP-V-RED` | V | v.red.{sum,max,min,argmax} (tree reduce to lane 0 / x-reg) |
| 0x13 | `OP-V-SFU` | V | v.rcp/v.exp/v.tanh/v.sqrt (approx + Newton steps in f16) |
| 0x14 | `OP-V-PERM` | V | v.shuffle/v.zip/v.unpack/v.rope |
| 0x15 | `OP-V-MASK` | V | v.mask.gen (causal/window/alibi → p-reg) |
| 0x16 | `OP-V-CMP` | V | v.cmpeq/lt/gt → p-reg |
| 0x17 | `OP-V-MOV` | V | v.mov, v.splat (x→v), v.extract (v→x) |
| 0x20 | `OP-T-MMA` | T | mma.desc: D(acc) = A×B + D, formats/scales from TD64 |
| 0x21 | `OP-T-MMAG` | T | mma.group: grouped-GEMM descriptor-list walk |
| 0x22 | `OP-T-MMAS` | T | mma.sparse: 2:4 / block-sparse MMA |
| 0x23 | `OP-T-EPI` | T | epilogue vector snippet on acc tile (act fn, scale, bias) |
| 0x24 | `OP-T-ACC` | T | acc.load/acc.store/acc.clear (acc ↔ SRAM moves) |
| 0x30 | `OP-A-FWD` | T | attn.fwd: fused FA tile (Q in acc, K/V descriptors) |
| 0x31 | `OP-A-CFG` | T | attn.mask.cfg: mask-mode parameters (causal/window/GQA…) |
| 0x40 | `OP-M-GATHER` | M | gather (index v-reg → elements) |
| 0x41 | `OP-M-SCATTER` | M | scatter |
| 0x42 | `OP-M-PF` | M | prefetch (line count in imm20) |
| 0x50 | `OP-D-COPY` | D | dma.copy: TD64-guided async copy HBM/L2→scratch |
| 0x51 | `OP-D-KV` | D | dma.gather.kv: KV page-list gather (§spec 13.5) |
| 0x52 | `OP-D-CMP` | D | cmp.line/exp.line: compress/expand on copy path |
| 0x60 | `OP-Y-GRP` | Y | grp.commit (arm group), grp.wait |
| 0x61 | `OP-Y-BAR` | Y | bar.arrive, bar.wait (barrier id + count) |
| 0x62 | `OP-Y-FENCE` | Y | fence.mem (scope: ncc/chiplet/pkg/host) |
| 0x70 | `OP-C-COLL` | C | col.allreduce/allgather/reducescatter/bcast/alltoall |
| 0x71 | `OP-C-BAR` | C | col.barrier (domain-wide) |
| 0x78 | `OP-Q-SCALE` | V | qnt.scale/qnt.pack/qnt.dequant (scale-table driven) |
| 0x79 | `OP-MOE` | V/T | moe.topk/moe.permute/moe.scatter (§spec 7) |

Unassigned opcodes trap (`EXC_ILLEGAL`).

---

## 5. TD64 — the 64-byte tensor descriptor (normative layout)

```
byte  field                   width   notes
─────────────────────────────────────────────────────────────────────
 0    base_ptr                48b     device VA of first element
 6    group_next              16b     index of next TD64 in a group list (0 = end)
 8    extent_M, extent_N, K   16b×3   tile extents (0 = unused dim)
14    leading_dim             16b     elements between rows
16    stride[0..3]            16b×4   4D strides (batch/head/split/…)
24    fmt_a / fmt_b / fmt_acc 4b×3    0=bf16 1=fp16 2=tf32 3=fp32 4=fp8e4m3
                                      5=fp8e5m2 6=mxfp4 7=nvfp4 8=int8 9=int4
                                      10=fp64 (vector path only)
27    scale_mode              4b      0=none 1=per-tensor 2=per-channel 3=per-token
                                      4=per-block-16 5=per-block-32
28    scale_ptr               48b     VA of scale table (format fp32/fp8e8m0-class)
34    sparsity_mode           2b      0=dense 1=2:4 2=block-128 3=block-64
34.2  meta_ptr                46b     sparsity metadata VA (when sparsity_mode≠0)
40    mask_mode               3b      0=none 1=causal 2=sliding-window 3=gqa-map
                                      4=alibi 5=block-bitmap (ptr in aux)
40.3  aux_ptr                 45b     mask/bitmap/epilogue-snippet VA
46    bankmap                 8b      SRAM bank-affine layout code (§spec 12.3)
47    flags                   8b      bit0=acc-preload bit1=writeback-en
                                      bit2=compress-on-write bit3=streaming(bypass L2)
                                      bit4=high-retention bit5=dpe-guard-en
48    epilogue                16b     epilogue program ref (act fn, scale, bias src)
50    reserved                14B     must be 0
```

`mk.td64` builds a TD64 in a t-register from scalar operands; `ld.desc` loads one from
memory; fields can be patched individually (group lists reuse a template TD64 and
patch only base_ptr/extents — this is the MoE fast path, §spec 17.4).

---

## 6. Asynchronous execution model (normative)

### 6.1 Async groups

* Every async instruction (T/D/M-gather/C/Q-standalone/MOE) names a group `g0..g15`
  via the `grp` field. Issuing the instruction **enqueues** its operation on the
  target engine and increments the group's outstanding counter.
* `grp.commit gN` snapshots the current enqueue point (no new work is added to gN
  after commit unless re-armed).
* `grp.wait gN` blocks the scalar core until gN's outstanding counter reaches zero.
  It is the **only** way scalar code observes tensor/DMA completion.
* Groups are independent: work in g1 may overtake uncommitted work in g0 **unless**
  a dependency exists through the accumulator/SRAM (see 6.2).

### 6.2 Memory ordering rules (M1–M8)

* **M1 (engine-internal order):** operations within one group, on one engine, to
  overlapping SRAM/acc regions, execute in issue order.
* **M2 (acc hazards):** an MMA and an `acc.store/acc.load` naming the same acc tile
  in the same group are ordered by issue (hardware interlock). Across groups they are
  **unordered** — software must `grp.wait` between them.
* **M3 (DMA→compute):** an MMA reading a scratch region filled by a DMA in group gN
  must either be in gN (issue-ordered after the DMA) or be issued after
  `grp.wait gN`. The hardware provides no cross-group tracking of scratch addresses.
* **M4 (compute→DMA):** storeback DMAs follow the same rule symmetrically.
* **M5 (fence scopes):** `fence.mem {ncc|chiplet|pkg|host}` makes all prior completed
  async writes visible at the named scope. Host-visible writes require `host` scope.
* **M6 (collectives):** `col.*` operations are ordered with local work only through
  groups and fences; the collective engine is a separate ordering domain.
* **M7 (KV engine):** `dma.gather.kv` results are ordered like DMA (M3/M4); page-table
  edits by the runtime require a `pkg`-scope fence before issuing gathers that depend
  on them.
* **M8 (no speculation across traps):** engines may not retire writes from an
  instruction that trapped; imprecise traps are forbidden for writes, allowed for
  read-side faults (reported via group error bit, §8).

### 6.3 Completion & errors

Each group has an 8-bit status: `done`, `error`, `error_code`. `grp.wait` returns the
status in `x`-register rd. Errors (malformed TD64, ECC-uncorrectable, DPE guard trip)
set `error` and abort remaining operations in the group.

### 6.4 Barriers

* `bar.arrive bN, count` / `bar.wait bN`: 64-bit counting barriers, usable across
  tasks on the same NCC and (via the barrier network, §spec 18) across NCCs.
* Barriers are the **only** inter-task ordering mechanism.
* `bar.wait` is task-switchable: a blocked task yields the NCC to another ready task.

---

## 7. CSR map (selected)

| addr | name | access | content |
|---|---|---|---|
| 0x001 | `taskid` | RO | task slot id (0..7) |
| 0x002 | `nccid` / `chipletid` | RO | physical ids |
| 0x010 | `gstat[0..15]` | RO | group status (done/error/code) |
| 0x020 | `dpe_ctrl` | RW | guard-rail policy, exception mask |
| 0x021 | `dpe_digest_ptr` | RW | where statistics collectors write |
| 0x030 | `pmc_sel[0..7]` | RW | perf-counter event select (§spec 20.6) |
| 0x038 | `pmc[0..7]` | RO | perf counters |
| 0x040 | `exc_cause` | RO | last exception |
| 0x050 | `wfi_task_ctl` | RW | task yield/halt control |
| 0x7F0 | `impl_rev` | RO | ISA rev + RTL rev |

---

## 8. Exceptions

| code | name | cause | precise? |
|---|---|---|---|
| 0x01 | `EXC_ILLEGAL` | unassigned opcode / bad field | precise |
| 0x02 | `EXC_TD_MALFORMED` | TD64 fails validation at engine issue | group error (M8) |
| 0x03 | `EXC_BANK_CONFLICT` | descriptor bankmap collides with in-flight group (§spec 18 backstop) | group error |
| 0x04 | `EXC_DPE_GUARD` | precision overflow risk flag raised (§spec 8.1) | advisory (flag) or group error (if masked off) |
| 0x05 | `EXC_ADDR` | device VA miss / protection fault | precise for scalar ld/st; group error for DMA |
| 0x06 | `EXC_ECC` | uncorrectable SRAM/HBM ECC | group error + host interrupt |
| 0x07 | `EXC_COLL` | collective protocol error (comm mismatch) | collective abort + host interrupt |

Trap delivery: scalar-precise traps vector through `mtvec`-class CSR; group errors are
delivered at the next `grp.wait` (software polls or enables the error interrupt).

---

## 9. Task binary format (assembler output, runtime input)

```
offset  section
0x000   header: magic "NXT1", isa_rev, n_task_slots, sram_footprint_bytes,
        acc_tiles_mask, engine_mask, td_table_count, entry_pc
0x040   td_table: TD64[count] (templates; runtime patches base_ptr per launch)
...     .text: 64-bit instructions
...     .const: immediates, scale tables, epilogue snippets
...     .reloc: runtime patch list (which TD64 fields bind to which launch args)
```

The Global Scheduler reads `sram_footprint_bytes`, `acc_tiles_mask`, `engine_mask`
from the header for admission control (§spec 18.1) **without parsing the code**.

---

## 10. Compatibility rules

* ISA v1 binaries remain runnable on v2+ hardware (superset guarantee at the
  instruction level; TD64 reserved bytes may gain meaning — v1 writes 0, which must
  remain the "disabled" encoding).
* NKL source (§spec 19.7) is the long-term compatibility surface; hand assembly is
  supported but not the portability contract.

---

## 11. Open items (tracked, must close before RTL freeze)

| # | item | owner | status |
|---|---|---|---|
| I1 | Formal memory-model proof of M1–M8 on the s_core+sync+DMA slice (§spec 25) | verification | open |
| I2 | `mma.group` list-walk restart semantics on mid-list trap | arch | open |
| I3 | Epilogue snippet sandboxing (can a user hook corrupt acc of another task?) | arch+sec | open |
| I4 | FP4 block-scale exception rounding rules (ties, NaN handling per format) | numerics | open |
| I5 | Collective descriptor layout (C-type `coll descriptor` struct) | interconnect | open |
