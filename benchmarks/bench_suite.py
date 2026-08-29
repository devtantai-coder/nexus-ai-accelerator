#!/usr/bin/env python3
"""
NEXUS Benchmark Suite — §29/B roofline + performance sweeps.

Measures the optimization impact of:
  - compiler autotune tiling
  - FP8/FP4 + compression bandwidth saving
  - T2 cache + overlap model
  - Batch/sequence scaling

Uses both T1 (roofline analytic) and T2 (cycle-approx) for cross-validation.

Usage:
  python3 benchmarks/bench_suite.py              # full sweep
  python3 benchmarks/bench_suite.py --quick      # smoke (single shape)
  python3 benchmarks/bench_suite.py --json out.json
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator", "t1"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator", "t2"))

import simulator.t1.nexus_roofline as t1
import simulator.t2.nexus_sim as t2
from compiler.nexus_graph import build_mlp_graph, build_decode_graph, build_attention_graph, compile_graph

def roofline_plot_data():
    """Generate roofline OI vs attainable TFLOPS for plotting."""
    pts = []
    for oi in [0.5, 1, 2, 5, 10, 50, 100, 181, 363, 500, 1000, 5000]:
        attain = min(t1.peak("bf16"), t1.HBM_BW * oi)
        pts.append({"oi": oi, "attain_tflops": attain / 1e12})
    return pts

def bench_gemm_sweep():
    """GEMM shapes covering §1.3 census regimes."""
    shapes = [
        (4096, 8192, 8192, 0, "prefill-large"),
        (1, 8192, 8192, 4, "decode-b1"),
        (64, 8192, 8192, 4, "decode-b64"),
        (8192, 28672, 8192, 0, "mlp-ffn"),
        (128, 128, 128, 0, "tiny"),
        (4096, 10240, 8192, 0, "qkv"),
    ]
    out = []
    for M, N, K, fmt, label in shapes:
        t, fl, byts, brk = t2.gemm_seconds(M, N, K, fmt)
        oi = fl / byts
        roof = min(t1.peak("bf16") if fmt == 0 else t1.peak("fp8"), t1.HBM_BW * oi)
        mfu = fl / t / (t1.peak("bf16") if fmt == 0 else t1.peak("fp8")) * 100
        out.append({"label": label, "shape": f"{M}x{N}x{K}", "fmt": t2.FMT_NAME[fmt],
                     "us": t*1e6, "tflops": fl/t/1e12, "oi": oi,
                     "roof_tflops": roof/1e12, "mfu_pct": mfu,
                     "bound": "compute" if fl/t >= roof*0.95 else "bandwidth"})
    return out

def bench_decode_scaling():
    """Decode tok/s vs batch and context (memory-bound regime)."""
    out = []
    for batch in [1, 16, 64, 128]:
        for ctx in [2048, 8192, 32768]:
            r = t2.run_llm(f"decode_b{batch}_ctx{ctx}", batch, ctx, 80, True, fmt_w=4)
            out.append({"batch": batch, "ctx": ctx, "tok_s": r["tok_s"],
                         "ms_per_tok": r.get("ms_per_token", 0),
                         "tflops": r["tflops_eff"], "mfu": r.get("mfu_pct", 0)})
    return out

def bench_compiler_autotune():
    """Compare baseline vs autotune tiling."""
    g1 = build_mlp_graph()
    r_base = compile_graph(g1, verbose=False)
    g2 = build_mlp_graph()
    r_tune = compile_graph(g2, verbose=False, autotune=True)
    g3 = build_mlp_graph()
    r_fp8 = compile_graph(g3, verbose=False, autotune=True, compress=1.4, fmt_elem=1)
    return {
        "baseline_us": r_base["total_time_s"]*1e6,
        "autotune_us": r_tune["total_time_s"]*1e6,
        "autotune_speedup": r_base["total_time_s"]/r_tune["total_time_s"] if r_tune["total_time_s"] else 1,
        "fp8_compress_us": r_fp8["total_time_s"]*1e6,
        "fp8_speedup": r_base["total_time_s"]/r_fp8["total_time_s"] if r_fp8["total_time_s"] else 1,
    }

def bench_t2_cache():
    """Measure T2 gemm cache hit rate after warm-up."""
    t2._gemm_cache.clear()
    t2._attn_cache.clear()
    t0 = time.perf_counter()
    for _ in range(5):
        t2.run_llm("warm", 1, 8192, 80, True)
    t_warm = time.perf_counter() - t0
    hits = t2._GEMM_CACHE_HITS
    return {"warm_5x_time_s": t_warm, "gemm_cache_size": len(t2._gemm_cache),
            "gemm_cache_hits": hits}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    start = time.perf_counter()
    res = {}

    print("="*72)
    print("NEXUS Benchmark Suite — performance & optimization report")
    print("="*72)

    print("\n[1] Roofline knee")
    rk = roofline_plot_data()
    for p in rk:
        if p["oi"] in (181, 363):
            print(f"  OI={p['oi']:<6} → {p['attain_tflops']:>7.1f} TFLOPS (knee)")
    res["roofline"] = rk

    print("\n[2] GEMM sweep (T2 cycle-approx)")
    gs = bench_gemm_sweep()
    if args.quick:
        gs = gs[:2]
    for g in gs:
        print(f"  {g['label']:<16} {g['shape']:<16} {g['fmt']:<8} "
              f"{g['tflops']:>6.1f} TF  OI={g['oi']:>7.1f}  mfu={g['mfu_pct']:>4.1f}%  [{g['bound']}]")
    res["gemm_sweep"] = gs

    if not args.quick:
        print("\n[3] Decode scaling (tok/s vs batch/ctx)")
        ds = bench_decode_scaling()
        for d in ds[:6]:
            print(f"  b={d['batch']:<4} ctx={d['ctx']:<6} {d['tok_s']:>8.1f} tok/s  {d['tflops']:>6.1f} TF")
        print(f"  ... {len(ds)} points total")
        res["decode_scaling"] = ds

    print("\n[4] Compiler autotune + compression")
    ca = bench_compiler_autotune()
    print(f"  baseline:      {ca['baseline_us']:.1f} us")
    print(f"  autotune:      {ca['autotune_us']:.1f} us  ({ca['autotune_speedup']:.2f}x)")
    print(f"  FP8+1.4x cmp:  {ca['fp8_compress_us']:.1f} us  ({ca['fp8_speedup']:.2f}x)")
    res["compiler"] = ca

    print("\n[5] T2 cache performance")
    tc = bench_t2_cache()
    print(f"  5× decode warm: {tc['warm_5x_time_s']*1e3:.1f} ms  "
          f"cache {tc['gemm_cache_size']} entries, {tc['gemm_cache_hits']} hits")
    res["t2_cache"] = tc

    print("\n[6] End-to-end: graph → NXT1 → T2")
    from compiler.nexus_graph import build_mlp_graph
    from runtime.nxt1 import load_nxt
    import tempfile
    from compiler.nexus_graph import emit_nxt
    g = build_mlp_graph()
    with tempfile.NamedTemporaryFile(suffix=".nxt", delete=False) as fh:
        path = fh.name
    emit_nxt(g, path)
    task = load_nxt(path)
    sim = t2.Sim()
    sim.run(task)
    r = sim.report("mlp.nxt")
    print(f"  mlp.nxt: {r['time_us']:.1f} us  {r['tflops_eff']:.1f} TF  mfu={r.get('mfu_pct',0):.1f}%")
    os.unlink(path)
    res["e2e"] = r

    elapsed = time.perf_counter() - start
    print(f"\nTotal bench time: {elapsed:.2f}s")
    print("="*72)

    if args.json:
        d = os.path.dirname(args.json)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"JSON written: {args.json}")

if __name__ == "__main__":
    main()
