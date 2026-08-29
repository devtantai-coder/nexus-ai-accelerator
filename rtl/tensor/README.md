# rtl/tensor — Tensor Engine

| File | Function | Status |
|---|---|---|
| `te_array.sv` | Output-stationary systolic MMA array (parametric N; spec N=128). Input skew, K-loop accumulate, row-drain with clear-on-read. `PE_MODE=0` integer datapath (control proof); `PE_MODE=1` instantiates `te_bf16_mac` per PE; `PE_MODE=2` instantiates `te_fp8_mac` per PE (W_IN=8, broadcast E8M0 block scale). | **RTL v0 — simulated PASS** (PE modes 0/1/2) |
| `te_bf16_mac.sv` | BF16×BF16+FP32→FP32 fused MAC, single IEEE RN-even rounding, exact 16-bit product normalized to 24 bits before alignment. v0 flushes denormals/subnormals, default NaN. | **RTL v0 — bit-exact vs exact golden (16/16)** |
| `te_acc_rf.sv` | Accumulator register file (64× 128×128×FP32 tiles) — replaces drain mux at N=128 | **RTL v0 — functional** |
| `te_epilogue.sv` | Epilogue vector pipe (act fn, scale, bias, quantize) | **RTL v0 — stub, bias+act** |
| `te_fmt_cvt` | operand conversion + block-scale apply — implemented in `rtl/quant/te_fmt_cvt.sv` (FP8→BF16, 708/708 bit-exact) | see rtl/quant |
| `te_sparse_skip.sv` | 2:4 metadata MAC-skip + block-mask skip (§9) | **RTL v0 — stub** |
| `td64_walker` | TD64 descriptor engine (incl. `mma.group` list walk) — implemented in `rtl/moe/td64_walker.sv` | see rtl/moe |

Protocol summary (normative: `isa/nexus_isa_v1.md` §5–6): descriptor-driven async MMA,
async-group completion, bank-affine operand fetch (spec §12.3).
