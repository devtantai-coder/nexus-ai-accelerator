# NEXUS Verification

## Current status

| Testbench | Target | Tool | Status |
|---|---|---|---|
| `tb_te_array.sv` | `rtl/tensor/te_array.sv` (integer systolic, PE_MODE=0) | Icarus Verilog 12 (`-g2012`) | **PASSING** (3/3 tests) |
| `tb_te_array_fp.sv` | `te_array.sv` PE_MODE=1 + `te_bf16_mac.sv` (BF16×BF16+FP32) | Icarus Verilog 12 (`-g2012`) | **PASSING** (16/16 bit-exact) |
| `tb_te_array_fp8.sv` | `te_array.sv` PE_MODE=2 + `te_fp8_mac.sv` (FP8 systolic GEMM) | Icarus Verilog 12 (`-g2012`) | **PASSING** (16/16 bit-exact) |
| `tb_te_array_auto.sv` | `te_array.sv` AUTO_DRAIN=1 (progressive result streaming) | Icarus Verilog 12 (`-g2012`) | **PASSING** (3/3: bit-exact results, start→done = K+2N+2 cycles, back-to-back) |
| `tb_te_fmt_cvt.sv` | `rtl/quant/te_fmt_cvt.sv` (FP8 E4M3/E5M2 → BF16 + E8M0 scale) | Icarus Verilog 12 (`-g2012`) | **PASSING** (708/708 bit-exact, exhaustive) |
| `tb_fp8_mac.sv` | `rtl/quant/te_fp8_mac.sv` (FP8×FP8+FP32 composed datapath) | Icarus Verilog 12 (`-g2012`) | **PASSING** (1861/1861 bit-exact) |
| `tb_te_epilogue.sv` | `rtl/tensor/te_epilogue.sv` (bias + ReLU/SiLU/GELU) | Icarus Verilog 12 (`-g2012`) | **PASSING** (256 cases × 4 modes; bias/relu bit-exact, silu/gelu within 2⁻⁹) |
| `tb_te_sparse_skip.sv` | `rtl/tensor/te_sparse_skip.sv` (2:4 + block skip decisions) | Icarus Verilog 12 (`-g2012`) | **PASSING** (6/6 incl. phase accounting) |
| `tb_td64_walker.sv` | `rtl/moe/td64_walker.sv` (TD64 group-list walk, pipelined v1.1) | Icarus Verilog 12 (`-g2012`) | **PASSING** (3/3 tests incl. cycle guard) |
| `tb_softmax_online.sv` | `rtl/attention/softmax_online.sv` + `exp_lut.sv` + `rtl/vector/fp32_{addsub,mul}.sv` (FA2 recurrence) | Icarus Verilog 12 (`-g2012`) | **PASSING** (20/20 cases; m_new bit-exact, p/alpha/l within LUT tolerance) |
| `tb_fp32_ops.sv` | `rtl/vector/fp32_addsub.sv` + `fp32_mul.sv` (standalone) | Icarus Verilog 12 (`-g2012`) | **PASSING** (2420 add/sub + 1800 mul bit-exact, incl. specials/cancellation/over-underflow) |
| `tb_group_exec.sv` | **integration**: `td64_walker.sv` → controller → `te_array.sv` (2-group `mma.group` chain) | Icarus Verilog 12 (`-g2012`) | **PASSING** (both C matrices exact; valid/ready backpressure exercised) |

One command: `bash verification/run_all.sh` → **21 checks, all PASS**.

## Running the testbenches

```bash
# integer systolic control proof
iverilog -g2012 -o /tmp/tb_te_array rtl/tensor/te_array.sv verification/tb_te_array.sv
vvp /tmp/tb_te_array

# BF16 floating-point GEMM (regenerate vectors first if RTL/golden change)
python3 verification/vectors/gen_fp_vectors.py
iverilog -g2012 -I verification -o /tmp/tb_fp \
    rtl/tensor/te_bf16_mac.sv rtl/tensor/te_array.sv verification/tb_te_array_fp.sv
vvp /tmp/tb_fp

# FP8 -> BF16 conversion (exhaustive)
python3 verification/vectors/gen_fmt_vectors.py
iverilog -g2012 -I verification -o /tmp/tb_fmt \
    rtl/quant/te_fmt_cvt.sv verification/tb_te_fmt_cvt.sv
vvp /tmp/tb_fmt

# TD64 descriptor walk
iverilog -g2012 -o /tmp/tb_walk \
    rtl/moe/td64_walker.sv verification/tb_td64_walker.sv
vvp /tmp/tb_walk

# FA2 online softmax
python3 verification/vectors/gen_softmax_vectors.py
iverilog -g2012 -I verification -I rtl/attention -o /tmp/tb_sm \
    rtl/vector/fp32_addsub.sv rtl/vector/fp32_mul.sv \
    rtl/attention/exp_lut.sv rtl/attention/softmax_online.sv \
    verification/tb_softmax_online.sv
vvp /tmp/tb_sm

# FP32 add/sub/mul standalone (specials, cancellation, overflow/underflow)
python3 verification/vectors/gen_fp32_vectors.py
iverilog -g2012 -I verification -o /tmp/tb_f32 \
    rtl/vector/fp32_addsub.sv rtl/vector/fp32_mul.sv verification/tb_fp32_ops.sv
vvp /tmp/tb_f32

# integration: descriptor walk -> execute -> drain (mma.group end-to-end)
iverilog -g2012 -o /tmp/tb_ge \
    rtl/moe/td64_walker.sv rtl/tensor/te_array.sv verification/tb_group_exec.sv
vvp /tmp/tb_ge

# AUTO_DRAIN progressive result streaming (v1.1)
iverilog -g2012 -o /tmp/tb_auto rtl/tensor/te_array.sv \
    verification/tb_te_array_auto.sv
vvp /tmp/tb_auto

# FP8 systolic array
iverilog -g2012 -I verification -o /tmp/tb_f8a \
    rtl/quant/te_fmt_cvt.sv rtl/quant/te_fp8_mac.sv \
    rtl/tensor/te_bf16_mac.sv rtl/tensor/te_array.sv \
    verification/tb_te_array_fp8.sv
vvp /tmp/tb_f8a

# FP8 composed MAC
iverilog -g2012 -I verification -o /tmp/tb_f8m \
    rtl/quant/te_fmt_cvt.sv rtl/quant/te_fp8_mac.sv \
    rtl/tensor/te_bf16_mac.sv verification/tb_fp8_mac.sv
vvp /tmp/tb_f8m

# fused epilogue (bias + relu/silu/gelu)
python3 verification/vectors/gen_epilogue_vectors.py
iverilog -g2012 -I verification -I rtl/attention -o /tmp/tb_ep \
    rtl/vector/fp32_addsub.sv rtl/vector/fp32_mul.sv \
    rtl/attention/exp_lut.sv rtl/tensor/te_epilogue.sv \
    verification/tb_te_epilogue.sv
vvp /tmp/tb_ep

# 2:4 sparse skip decisions
iverilog -g2012 -o /tmp/tb_ss \
    rtl/tensor/te_sparse_skip.sv verification/tb_te_sparse_skip.sv
vvp /tmp/tb_ss
```

Integer tests: (T1) deterministic all-ones 8×16×8 GEMM, (T2) random signed operands vs
golden model, (T3) back-to-back runs verifying clear-on-read drain.

BF16 test: 4×4 array, K=32, random + directed vectors (identical exponents, zero
operands, exact cancellation, wide exponent gap). Golden is generated by
`vectors/gen_fp_vectors.py` using **exact integer arithmetic with a single IEEE
RN-even rounding per accumulate step** — the comparison is bit-exact.

Lessons recorded (spec §25.2 discipline starts here):
* TB data-driving must use non-blocking assignments — a blocking-assignment race at
  `posedge` shifted operand columns by one cycle and was invisible to the all-ones
  test (shift-invariant stimulus). Always include alignment-sensitive random tests.
* A 16-bit product mantissa in the FP MAC loses up to 26 ULP: the normalized sum can
  carry <24 significant bits, and the normalization left-shift amplifies the sticky
  uncertainty. Fix (proven bit-exact): normalize the product mantissa to 24 bits
  before alignment (`prod_m<<8`, `pos−8`). See `te_bf16_mac.sv` header comment.
* Fixed-point constants must be sized with a margin bit: `LOG2E_Q14 = 23637` in a
  `signed [14:0]` localparam wrapped to −9131 and silently inverted the exp() sign
  (15-bit signed max = 16383). Sanity-check one known value (exp(−1) ≈ 0.368) before
  running full suites.
* Magnitude clamps must act on the OUTPUT, not on intermediate registers: zeroing
  `mag_q` for |x| ≥ 32 read back as x = 0 → exp = 1.0 instead of 0.
* iverilog 12 gotchas accumulated: no `automatic` in always blocks, no `always_comb`
  variable part-selects (use `always @(*)` + shifts), no unpacked-array assignment
  patterns (use packed vectors), no `break` in loops, no typed task/function ports;
  a sized literal cannot take a parameter name (`16'dK1` is illegal — use a sized
  localparam). `$realtobits` returns 64-bit (double) — never assign into a 32-bit
  wire (silently truncates to 0); `$shortrealtobits` does not exist in iverilog,
  so fp32 goldens must come from generated vector files, not SV real math.
* Restoring dividers must size the remainder register for the WORST shift: a Q1.23
  24-iteration divide needs num<<24 → 49 bits; a 26-bit r silently wrapped to zero
  and produced all-zero outputs (caught by the epilogue smoke test).
* valid/ready handshakes must be sampled as **both** high in the same cycle: a
  consumer that accepts on `valid` alone while its own `ready` register is still
  low consumes an item the producer never saw accepted — the producer re-presents
  it forever (tb_group_exec re-executed one TD 5× before the fix).
* `te_array.busy` stays asserted through the drain-wait state; the cue to start
  draining is `compute_done`, not `!busy` (waiting for `!busy` deadlocks).
* Systolic feed alignment: the array enters S_COMPUTE one edge after sampling
  `start`, so the first operand column (k=0) must be held for the first
  `in_valid` cycle — advancing the column counter on that cycle silently drops
  k=0 and shifts every partial sum.
* AUTO_DRAIN wavefront math must be cycle-derived, not estimated: three successive
  threshold guesses (K+N+r−1, K+N+r+1, K+N+r) disagreed with simulation (last-column
  mismatches = off-by-one product, or a deadlock when a stale `row_cnt` from the
  previous run made the emission threshold unreachable). The measured-correct
  form: row r streams when cnt ≥ K+N+r; clear-on-read then fires strictly after
  row r's last product edge. Reset ALL emission state on run boundaries.
* Pointer-chasing walkers can hide fetch latency but never the dependency itself:
  with a 1-cycle-ack memory the successor fetch can only issue once the current
  descriptor is captured — 2 cycles/group is the floor (down from 5-6 in v1.0),
  and the parked-prefetch handover must be bubble-free or a consumer stall
  serializes the whole chain again.

## Planned

UVM environments per §25: async-model formal slice, TD64 validation, KV page-table
races, DPE guard-rail corner sweeps, NoC deadlock-freedom proofs. FP special-value
corner suite (inf/NaN/denormal/subnormal) beyond the v0 flush semantics.
