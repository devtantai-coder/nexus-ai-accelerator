#!/usr/bin/env python3
"""
NEXUS T1 — Analytical Performance Model (spec §23, Tier T1).
=============================================================

Reproduces the [THEORETICAL] headline numbers of the NEXUS X1 specification
from first principles and cross-checks the §26 projections with simple
roofline / traffic models. Any discrepancy vs the spec fails the run — this
tool is the executable source of truth for the numbers in the document.

Usage:
    python3 simulator/t1/nexus_roofline.py            # report + checks
    python3 simulator/t1/nexus_roofline.py --json r.json
"""
import argparse
import json
import math
import sys

# --------------------------------------------------------------------------
# X1 design constants (spec §2.2 — keep in sync with the document)
# --------------------------------------------------------------------------
N_NCC         = 32                 # compute clusters per package
TE_MACS       = 128 * 128          # BF16 MACs per cycle per Tensor Engine
F_BOOST       = 1.7e9              # Hz, boost clock
F_SUSTAINED   = 1.55e9             # Hz, thermal steady state
VEC_FLOPC     = 2048               # FP32-equiv vector FLOP/cycle per NCC
HBM_STACKS    = 8
HBM_BITS      = 1024               # interface bits per stack
HBM_PIN_BPS   = 9.6e9              # bits/s per pin (HBM3E class)
HBM_GB_STACK  = 32                 # GB per 8-Hi stack (32 Gb dies)
HBM_EFF_STREAM = 0.90              # §11.2 streaming-read efficiency
HBM_EFF_MIXED  = 0.82              # §11.2 mixed R/W efficiency
TDP_W         = 1200.0
NXL_TBPS      = 1.8                # scale-up BW per package (TB/s, bidir)

HBM_BW  = HBM_STACKS * (HBM_BITS / 8) * HBM_PIN_BPS     # B/s  (= 9.8304 TB/s)
HBM_CAP = HBM_STACKS * HBM_GB_STACK                     # GB   (= 256)


def peak(fmt: str, f: float = F_BOOST) -> float:
    """Peak OPs/s for a format. [THEORETICAL]"""
    base = N_NCC * TE_MACS * 2 * f                      # BF16 FLOP/s
    table = {
        "bf16": base, "fp16": base,
        "tf32": base / 2,
        "fp8": base * 2, "int8": base * 2,
        "fp4": base * 4, "int4": base * 4,
        "fp32_vec": N_NCC * VEC_FLOPC * f,
        "fp64": N_NCC * VEC_FLOPC * f / 4 * 2,          # vector FP64 + tensor path, approx
    }
    return table[fmt]


def knee(fmt: str) -> float:
    """Roofline ridge point vs HBM, in OP/byte. [THEORETICAL]"""
    return peak(fmt) / HBM_BW


# --------------------------------------------------------------------------
# KV cache model (spec §13.5) — 70B-class reference model
# --------------------------------------------------------------------------
L70, HQ70, HKV70, D70 = 80, 64, 8, 128


def kv_bytes_per_token(elem_bytes: float) -> float:
    """KV bytes per context token, all layers (K and V)."""
    return 2 * L70 * HKV70 * D70 * elem_bytes


def kv_seq_gb(ctx: int, elem_bytes: float) -> float:
    return kv_bytes_per_token(elem_bytes) * ctx / 1e9


# --------------------------------------------------------------------------
# Inference models (spec §26.3)
# --------------------------------------------------------------------------
def attn_flops_per_token(ctx: int) -> float:
    """QK^T + PV FLOPs per generated token (all layers/heads)."""
    return 4 * L70 * HQ70 * D70 * ctx


def decode_aggregate(params_b: float, w_bytes: float, kv_elem: float,
                     ctx: int, batch: int, compress: float = 1.0):
    """Return (aggregate tok/s, binding constraint). Roofline min of BW/compute."""
    pk = peak("fp8") if w_bytes <= 1.0 else peak("bf16")
    weight_bytes = params_b * 1e9 * w_bytes
    kv_per_step = batch * kv_bytes_per_token(kv_elem) * ctx / compress
    bytes_per_step = weight_bytes + kv_per_step
    bw_steps = HBM_BW / bytes_per_step
    flops_per_tok = 2 * params_b * 1e9 + attn_flops_per_token(ctx)
    comp_steps = pk / (batch * flops_per_tok)
    steps = min(bw_steps, comp_steps)
    return steps * batch, ("bandwidth" if bw_steps <= comp_steps else "compute")


def prefill_seconds(params_b: float, ctx: int, mfu: float, fmt="bf16") -> float:
    flops = 2 * params_b * 1e9 * ctx
    return flops / (mfu * peak(fmt))


# --------------------------------------------------------------------------
# Scaling model (spec §16.3): overhead ~ a * n^b fitted to 96/88/78% points
# --------------------------------------------------------------------------
def scaling_eff(n: int) -> float:
    return 1.0 / (1.0 + 0.0118 * n ** 0.587)


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
RESULTS = []


def check(name, computed, expected, tol_pct, unit=""):
    err = abs(computed - expected) / abs(expected) * 100.0 if expected else 0.0
    ok = err <= tol_pct
    RESULTS.append({"name": name, "computed": computed, "expected": expected,
                    "err_pct": round(err, 2), "tol_pct": tol_pct, "ok": ok,
                    "unit": unit})
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    bf16, fp8, fp4, tf32 = peak("bf16"), peak("fp8"), peak("fp4"), peak("tf32")
    fvec = peak("fp32_vec")

    # --- §2.2 headline peaks -------------------------------------------------
    check("BF16 dense peak [PFLOPS]", bf16 / 1e15, 1.78, 1.0)
    check("FP8 peak [PFLOPS]", fp8 / 1e15, 3.57, 1.0)
    check("FP4 peak [PFLOPS]", fp4 / 1e15, 7.13, 1.0)
    check("TF32 peak [PFLOPS]", tf32 / 1e15, 0.89, 1.0)
    check("FP32 vector peak [TFLOPS]", fvec / 1e12, 111.0, 1.0)
    check("BF16 sustained @1.55GHz [PFLOPS]", peak("bf16", F_SUSTAINED) / 1e15, 1.63, 1.5)
    check("Perf/W BF16 boost [TFLOPS/W]", bf16 / 1e12 / TDP_W, 1.49, 1.5)

    # --- §11 HBM -------------------------------------------------------------
    check("HBM total BW [TB/s]", HBM_BW / 1e12, 9.83, 0.1)
    check("HBM capacity [GB]", HBM_CAP, 256, 0.1)
    check("HBM effective streaming [TB/s]", HBM_BW * HBM_EFF_STREAM / 1e12, 8.85, 1.0)

    # --- §1.2 roofline knees --------------------------------------------------
    check("Roofline knee BF16 [OP/B]", knee("bf16"), 181.0, 1.0)
    check("Roofline knee FP8 [OP/B]", knee("fp8"), 363.0, 1.0)

    # --- §13.5 KV cache math (70B-class) --------------------------------------
    check("KV/token BF16 [KB]", kv_bytes_per_token(2) / 1024, 320.0, 3.0)
    check("KV/token FP8 [KB]", kv_bytes_per_token(1) / 1024, 160.0, 3.0)
    check("KV/token INT4 [KB]", kv_bytes_per_token(0.5) / 1024, 80.0, 3.0)
    check("Seqs @128K ctx FP8 KV in 256GB", 256 / kv_seq_gb(131072, 1), 12.0, 8.0)
    check("Seqs @128K ctx INT4 KV in 256GB", 256 / kv_seq_gb(131072, 0.5), 24.0, 8.0)
    check("Seqs @2K ctx FP8 KV in 256GB", 256 / kv_seq_gb(2048, 1), 780.0, 5.0)

    # --- §26.3 decode projections ---------------------------------------------
    t_b1, m_b1 = decode_aggregate(70, 1.0, 1.0, 8192, 1)
    check("decode 70B FP8 b=1 8K ceiling [tok/s]", t_b1, 138.0, 2.0)
    assert m_b1 == "bandwidth"
    t_b1f, _ = decode_aggregate(70, 0.5, 1.0, 8192, 1)
    check("decode 70B FP4-w b=1 8K ceiling [tok/s]", t_b1f, 270.0, 2.0)
    t_b128, m_b128 = decode_aggregate(70, 1.0, 1.0, 8192, 128)
    check("decode 70B FP8 b=128 8K [tok/s agg]", t_b128, 5200.0, 3.0)
    assert m_b128 == "bandwidth", f"expected bandwidth-bound, got {m_b128}"
    t_b128c, _ = decode_aggregate(70, 1.0, 1.0, 8192, 128, compress=1.4)
    check("decode b=128 w/ 1.4x compression [tok/s agg]", t_b128c, 6530.0, 5.0)
    t_128k, m_128k = decode_aggregate(70, 1.0, 0.5, 131072, 16)
    check("decode 70B 128K INT4-KV b=16 [tok/s agg]", t_128k, 650.0, 5.0)
    t_128kc, _ = decode_aggregate(70, 1.0, 0.5, 131072, 16, compress=1.4)
    check("decode 128K b=16 w/ compression [tok/s agg]", t_128kc, 816.0, 6.0)

    # --- §26.2 training --------------------------------------------------------
    tpre = prefill_seconds(70, 8192, 0.55)
    check("prefill 70B 8K @55% MFU [s]", tpre, 1.17, 3.0)
    check("train eff. TFLOPS @55% MFU", 0.55 * bf16 / 1e12, 980.0, 2.0)

    # --- §16.3 scaling ----------------------------------------------------------
    check("scaling eff 8 pkg [%]", scaling_eff(8) * 100, 96.0, 2.0)
    check("scaling eff 64 pkg [%]", scaling_eff(64) * 100, 88.0, 2.5)
    check("scaling eff 256 pkg [%]", scaling_eff(256) * 100, 78.0, 3.0)

    # ---------------------------------------------------------------- report ---
    w = max(len(r["name"]) for r in RESULTS)
    nfail = 0
    print("=" * 78)
    print("NEXUS T1 analytical model — spec cross-check")
    print("=" * 78)
    for r in RESULTS:
        mark = "PASS" if r["ok"] else "FAIL"
        if not r["ok"]:
            nfail += 1
        print(f"[{mark}] {r['name']:<{w}}  computed={r['computed']:>10.2f} "
              f"spec={r['expected']:>9.2f}  err={r['err_pct']:>5.2f}% "
              f"(tol {r['tol_pct']}%)")
    print("-" * 78)
    print(f"key derived: BF16 peak {bf16/1e15:.4f} PF | HBM {HBM_BW/1e12:.4f} TB/s | "
          f"knee {knee('bf16'):.1f} OP/B | decode b1 ceiling {t_b1:.0f} tok/s "
          f"({m_b1})")
    print(f"summary: {len(RESULTS)-nfail}/{len(RESULTS)} checks passed")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"results": RESULTS, "constants": {
                "bf16_pflops": bf16 / 1e15, "hbm_tbps": HBM_BW / 1e12,
                "hbm_gb": HBM_CAP, "knee_bf16": knee("bf16")}}, fh, indent=2)
        print(f"json written: {args.json}")

    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
