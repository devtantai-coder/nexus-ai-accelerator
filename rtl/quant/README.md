# quant — RTL

Format/quantization engine (spec §4.2, §8).

| File | Function | Status |
|---|---|---|
| `te_fmt_cvt.sv` | FP8 E4M3/E5M2 → BF16 with MXFP-class E8M0 block scale (power-of-two exponent add). Exact conversion incl. FP8 subnormals; overflow → inf, underflow flush. | **RTL v0 — simulated PASS, 708/708 vectors bit-exact** (exhaustive all-512-codes + scale corners) |
| `quant_engine.sv` | BF16/FP32 → FP8/FP4 with E8M0 block scale (inverse path, §8.2) | **RTL v0 — stub** |

Run: see `verification/README.md` (`tb_te_fmt_cvt.sv`, vectors from
`verification/vectors/gen_fmt_vectors.py`).
