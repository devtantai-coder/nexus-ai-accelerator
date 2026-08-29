# simulator/t2 — NEXUS executable performance simulator

Cycle-approximate simulator of **one X1 package** (32 NCC, 128×128 TE each,
9.8304 TB/s HBM3E). One level below cycle-accurate RTL, one level above the
T1 analytic roofline. Everything it prints is **[ESTIMATED]** — executable
model, not silicon.

## Run

```bash
python3 simulator/t2/nexus_sim.py --selftest          # T1 cross-check + NXT1 loop
python3 simulator/t2/nexus_sim.py --workload decode_b1
python3 simulator/t2/nexus_sim.py --workload decode_b64
python3 simulator/t2/nexus_sim.py --workload prefill_8k
python3 simulator/t2/nexus_sim.py --workload gemm_sweep
python3 simulator/t2/nexus_sim.py --workload run:build/mlp.nxt   # run a compiler binary
```

## Model

* Per-engine busy-until timelines (TE / DMA advance independently →
  double-buffer overlap); `grp.wait` is a barrier (`t = max(timelines)`).
* GEMM: `ceil(M/128)·ceil(N/128)` tiles over 32 NCCs, per tile `K + 128
  (drain) + 16 (setup)` cycles scaled by format rate (FP8 2×, FP4 4×);
  HBM time = operand bytes / (BW × 0.82); total = max + first-tile load.
* Attention (FA2-class): FLOPs at 0.60 TE efficiency [ESTIMATED], KV
  re-read once per 128-row Q pass (§6.2 bound).
* 70B-class reference: L=80, hidden 8192, FFN 28672, GQA 64/8, d=128
  (same constants as T1 §26.3).

## Selftest guarantees

* decode b=1 ctx=8K within 25% of T1 `decode_aggregate` (T2 is the more
  pessimistic model: tile quantization + first-load latency).
* prefill cannot beat the T1 MFU=1.0 roofline floor.
* NXT1 round-trip (header + TD64 + insns) and execution of a 2-group
  `mma.group`, with walk semantics identical to `rtl/moe/td64_walker.sv`
  (head always executes; `group_next==0` terminates).

## Known model gaps (honesty list)

* No NoC/SLC/L2 contention model; HBM efficiency is a constant.
* Attention efficiency 0.60 is an assumption — calibrate against
  `rtl/attention` once `attn_pipe` lands.
* Epilogue/vector cost folded into GEMM drain; `acc.op` traffic is a
  fixed tile-move estimate.
* Single-package only: no tensor-parallel collective time yet (§16).
