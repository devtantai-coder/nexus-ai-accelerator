# vector — RTL

Vector/scalar FP datapath units (spec §4.4, §6.2).

| File | Function | Status |
|---|---|---|
| `fp32_addsub.sv` | FP32 add/subtract, single RN-even rounding. Same 28-bit field + sticky technique proven bit-exact in `te_bf16_mac` (both operands 24-bit normalized; subtraction borrow correction). v0 flush rules identical. | **RTL v0 — exercised by `tb_softmax_online` (20/20 PASS)** |
| `fp32_mul.sv` | FP32 multiplier: exact 24×24 mantissa product, single RN-even rounding, v0 flush rules. | **RTL v0 — exercised by `tb_softmax_online` (20/20 PASS)** |
| `vec_unit.sv` | 1024-lane vector unit (spec §5) 2 FMA/lane, reductions, SFU, permute — 16-lane slice stub | **RTL v0 — functional** |

Note: a dedicated bit-exact FP32 add/mul testbench with exhaustive corner
vectors is next on the verification list; current coverage rides on the
softmax golden (double-precision reference, tolerance-bounded).
