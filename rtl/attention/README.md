# attention — RTL

FlashAttention-2 datapath (spec §6.2).

| File | Function | Status |
|---|---|---|
| `exp_lut.sv` | Fixed-point exp unit: fp32 x (≤0) → Q1.23 probability. y = x·log2e in Q6.16, 32-entry 11-bit exp2 LUT + linear interpolation, power-of-two scaling with rounding. ~2^-10 relative accuracy (v0; production: §5 SFU, 14-bit + Newton). Clamps: x≥0 → 1.0, x≤−32 → 0. | **RTL v0 — simulated PASS** |
| `softmax_online.sv` | FA2 recurrence tile update for W=16 lanes: m_new = max(m_old, max(s)); alpha = exp(m_old − m_new); p_j = exp(s_j − m_new); l_new = l_old·alpha + Σp. Uses W+1× exp_lut, W× fp32_addsub, integer sum tree, fixed→fp32 conversion, 1× fp32_mul + 1× fp32_addsub. `first` flag handles the row's first tile. | **RTL v0 — simulated PASS, 20/20 cases (m_new bit-exact, p/alpha/l within LUT tolerance)** |
| `exp_lut_table.vh` | generated exp2 LUT (do not edit) | generated |
| `attn_pipe.sv` | fused Q@K → softmax → P@V pipeline with accumulator rescale by alpha (spec §6 bottleneck) | **RTL v0 — stub wiring softmax_online** |

Run: see `verification/README.md` (`tb_softmax_online.sv`, vectors from
`verification/vectors/gen_softmax_vectors.py`).

Debug lessons recorded (spec §25.2):
* `LOG2E_Q14 = 23637` declared `signed [14:0]` silently wrapped to −9131
  (15-bit signed max is 16383) — negative×negative made exp() return ~2^f > 1.
  Rule: size fixed-point constants with a margin bit, and sanity-check one
  known value (exp(−1) ≈ 0.368) before running full suites.
* The |x| ≥ 32 clamp must force the OUTPUT to 0, not zero the magnitude
  register (which reads back as x = 0 → exp = 1).
