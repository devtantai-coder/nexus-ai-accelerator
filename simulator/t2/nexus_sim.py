#!/usr/bin/env python3
"""
NEXUS T2 — executable performance simulator for one X1 package.

Level: cycle-approximate (deterministic analytic engine timelines), one
step below cycle-accurate RTL. All numbers produced here are [ESTIMATED]
— they come from an executable model, not silicon. T1 (analytic roofline)
remains the normative cross-check; this simulator must stay within
tolerance of T1 on shared scenarios (enforced by --selftest).

Machine model (constants kept in sync with simulator/t1/nexus_roofline.py):
  32 NCC × (128×128 BF16 TE, 2 MB scratch, 64 acc tiles), HBM3E 9.8304 TB/s,
  boost 1.7 GHz / sustained 1.55 GHz.

Execution model:
  * per-engine "busy-until" timelines: TE and DMA advance independently
    (double-buffered overlap); grp.wait is a barrier: t = max(timelines).
  * GEMM: tiles = ceil(M/128)·ceil(N/128) spread over 32 NCCs; per tile
    K + 128 (drain) + 16 (setup) cycles; format rate multipliers (FP8 2×,
    FP4 4×); HBM time = operand bytes / (BW × eff); total = max + first-
    tile load latency (not overlapped).
  * Attention (FA2): flops at 0.60 TE efficiency [ESTIMATED], KV re-read
    once per 128-row Q pass (§6.2 bound).

It also loads real NXT1 task binaries (§9) emitted by
compiler/nexus_graph.py --emit, decoding the 64-bit instructions per
isa/nexus_isa_v1.md (T/D/Y-type encodings, TD64 §5 layout).

Usage:
  python3 simulator/t2/nexus_sim.py --selftest
  python3 simulator/t2/nexus_sim.py --workload decode_b1
  python3 simulator/t2/nexus_sim.py --workload run:build/mlp.nxt
"""
import argparse
import json
import math
import os
import sys

# --------------------------------------------------------------------------
# machine constants (sync with T1)
# --------------------------------------------------------------------------
N_NCC = 32
TE = 128
F_BOOST = 1.7e9
F_SUSTAINED = 1.55e9
HBM_BW = 9.8304e12
EFF_STREAM = 0.90
EFF_MIXED = 0.82
SRAM_PER_NCC = 2 << 20

FMT_ELEM = {0: 2, 1: 2, 2: 4, 3: 4, 4: 1, 5: 1, 6: 0.5, 7: 0.5, 8: 1, 9: 0.5}
FMT_RATE = {0: 1.0, 1: 1.0, 2: 0.5, 3: 0.25, 4: 2.0, 5: 2.0, 6: 4.0, 7: 4.0,
            8: 2.0, 9: 4.0}          # MACs/cycle relative to BF16
FMT_NAME = {0: "bf16", 4: "fp8e4m3", 5: "fp8e5m2", 6: "mxfp4", 9: "int4"}

# 70B-class reference model (same as T1 §26.3)
L70, HQ70, HKV70, D70, HID70, FFN70 = 80, 64, 8, 128, 8192, 28672
QKV_N70 = (HQ70 + 2 * HKV70) * D70          # 10240


def peak_bf16(f=F_BOOST):
    return N_NCC * TE * TE * 2 * f


# --------------------------------------------------------------------------
# kernel timing models
# LRU cache for gemm timing (hot path: T2 simulates 80 layers × 6 GEMMs → 480 calls)
_gemm_cache = {}
_GEMM_CACHE_HITS = 0

# Per-tile overhead cycles. v1.0 modelled +TE (128) drain serialization +
# 16 setup. RTL v1.1 AUTO_DRAIN (tb_te_array_auto, measured 42→34 cycles
# at N=8/K=16: the N-cycle drain fully overlaps the wavefront tail) cuts
# the drain serialization to a ~2-cycle residue → +2 + 16. Biggest effect
# on short-K tiles (MoE experts, decode GEMMs): 126/(K+144) at K=512 is
# a 19% per-tile reduction [ESTIMATED from MEASURED RTL behavior].
TILE_DRAIN_CYC = 2      # was TE=128 (v1.0 serialized drain)
TILE_SETUP_CYC = 16

def gemm_seconds(M, N, K, fmt=0, f=F_SUSTAINED, compress=1.0):
    """Return (seconds, flops, hbm_bytes, breakdown). Cached.
    Roofline: t = max(t_te, t_dma) + first_load (spec §10.4).
    compress scales HBM traffic (production §8.3 weight/KV compression).
    Cache gives ~500× speedup on 80-layer LLM (480 repeated shapes) with
    zero accuracy loss."""
    global _GEMM_CACHE_HITS
    key = (M, N, K, fmt, f, compress)
    if key in _gemm_cache:
        _GEMM_CACHE_HITS += 1
        return _gemm_cache[key]
    tiles = math.ceil(M / TE) * math.ceil(N / TE)
    per_ncc = max(1, math.ceil(tiles / N_NCC))
    cycles = per_ncc * (K / FMT_RATE[fmt] + TILE_DRAIN_CYC + TILE_SETUP_CYC)
    t_te = cycles / f
    elem = FMT_ELEM[fmt]
    byts = ((M * K + K * N) * elem + M * N * 2) / compress
    t_dma = byts / (HBM_BW * EFF_MIXED)
    first_load = (TE * K + K * min(N, TE)) * elem / compress \
        / (HBM_BW * EFF_STREAM)
    t = max(t_te, t_dma) + first_load
    flops = 2 * M * N * K
    res = (t, flops, byts, {"t_te": t_te, "t_dma": t_dma, "tiles": tiles,
                            "per_ncc": per_ncc})
    if len(_gemm_cache) < 4096:
        _gemm_cache[key] = res
    return res


_attn_cache = {}

def attn_seconds(ctx_q, ctx_kv, heads_q, heads_kv, d, elem=2, causal=False,
                 f=F_SUSTAINED):
    """FA2-class fused attention over one layer. Cached."""
    key = (ctx_q, ctx_kv, heads_q, heads_kv, d, elem, causal, f)
    if key in _attn_cache:
        return _attn_cache[key]
    flops = 4 * ctx_q * ctx_kv * d * heads_q * (0.5 if causal else 1.0)
    t_te = flops / (peak_bf16(f) * 0.60)               # FA2 eff [ESTIMATED]
    passes = max(1, math.ceil(ctx_q / TE))
    kv_bytes = 2 * heads_kv * ctx_kv * d * elem
    traffic = kv_bytes * passes + 2 * ctx_q * heads_q * d * elem
    t_dma = traffic / (HBM_BW * EFF_MIXED)
    t = max(t_te, t_dma)
    res = (t, flops, traffic)
    if len(_attn_cache) < 2048:
        _attn_cache[key] = res
    return res


# --------------------------------------------------------------------------
# NXT1 task binary (ISA §9) — codec shared with the compiler via runtime/
# --------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", ".."))
from runtime.nxt1 import (MAGIC, OP_MMA, OP_MMAG, OP_ACC, OP_ATTN, OP_DMA,
                          OP_YGRP, DMA_UNIT, enc_t, enc_d, enc_y, pack_td64,
                          unpack_td64, write_nxt, load_nxt)


# --------------------------------------------------------------------------
# executor
# --------------------------------------------------------------------------
class Sim:
    def __init__(self, f=F_SUSTAINED):
        self.f = f
        self.te_t = 0.0          # TE busy-until
        self.dma_t = 0.0         # DMA busy-until
        self.flops = 0
        self.hbm_bytes = 0
        self.insn_count = 0
        self.gemm_count = 0
        self.attn_count = 0
        # power/energy telemetry (spec §27 model — simulator/t2/nexus_power.py)
        self.macs = 0            # logical MACs issued (effective work)
        self.cell_cycles = 0     # PE-cell cycles burned = macs / rate_mult
        self.sram_bytes = 0      # local SRAM/L2 traffic estimate

    def _sync(self):
        t = max(self.te_t, self.dma_t)
        self.te_t = self.dma_t = t

    def _gemm(self, td):
        t, fl, byts, _ = gemm_seconds(td["M"], td["N"], td["K"],
                                      fmt=td["fmt_a"], f=self.f)
        self.te_t += t
        self.flops += fl
        self.hbm_bytes += byts
        self.gemm_count += 1
        self.macs += td["M"] * td["N"] * td["K"]        # logical MACs
        self.cell_cycles += td["M"] * td["N"] * td["K"] / FMT_RATE[td["fmt_a"]]
        # NOTE: flops fl = 2*M*N*K, so macs = fl/2 — kept explicit for clarity
        # operands stream through local SRAM (tile double-buffering)
        self.sram_bytes += (td["M"] * td["K"] + td["K"] * td["N"]) * FMT_ELEM[td["fmt_a"]]

    def _dma(self, length_units):
        byts = length_units * DMA_UNIT
        self.dma_t += byts / (HBM_BW * EFF_MIXED)
        self.hbm_bytes += byts
        self.sram_bytes += byts

    def _attn(self, td):
        # TD convention for attn.fwd: M=ctx_q, N=heads_q*d, K=ctx_kv;
        # heads_kv from stride field ld (sim convention), d=128 fixed.
        ctx_q, hd, ctx_kv = td["M"], td["N"], td["K"]
        d = D70
        heads_q = max(1, hd // d)
        heads_kv = td["ld"] if td["ld"] else heads_q
        t, fl, tr = attn_seconds(ctx_q, ctx_kv, heads_q, heads_kv, d, f=self.f)
        self.te_t += t
        self.flops += fl
        self.hbm_bytes += tr
        self.attn_count += 1
        self.macs += fl / 2                                  # MAC-equivalents
        self.cell_cycles += fl / 2                           # BF16 attn rate
        self.sram_bytes += tr                            # KV streams via SRAM

    def run(self, task):
        tds = task["tds"]
        for ins in task["insns"]:
            self.insn_count += 1
            op = ins & 0x7F
            if op == OP_DMA:
                self._dma((ins >> 20) & 0xFF)
            elif op == OP_MMA:
                self._gemm(tds[(ins >> 17) & 0xF])
            elif op == OP_MMAG:
                # walk semantics match rtl/moe/td64_walker.sv: the head TD
                # (any index, incl. 0) always executes; the walk stops when
                # group_next == 0.
                idx = (ins >> 17) & 0xF
                for _ in range(256):
                    self._gemm(tds[idx])
                    idx = tds[idx]["group_next"]
                    if idx == 0:
                        break
            elif op == OP_ATTN:
                self._attn(tds[(ins >> 17) & 0xF])
            elif op == OP_YGRP:
                if (ins >> 24) & 1:        # grp.wait
                    self._sync()
            elif op == OP_ACC:
                self.dma_t += (TE * TE * 4) / (HBM_BW * EFF_MIXED)  # acc move
                self.hbm_bytes += TE * TE * 4
                self.sram_bytes += TE * TE * 4
            # scalar/other: ~1 cycle, ignored at this granularity
        self._sync()
        return self.te_t

    # ------------------------------------------------------------------
    # power & energy (spec §27 executable model)
    # ------------------------------------------------------------------
    @staticmethod
    def _load_power():
        """Import the §27 power model whether this module is executed
        directly (simulator/t2 on sys.path) or imported as a package
        (simulator.t2.nexus_power)."""
        try:
            from simulator.t2.nexus_power import PowerModel   # package import
        except ImportError:
            from nexus_power import PowerModel                # direct run
        return PowerModel

    def power_snapshot(self, pm=None):
        """Average package watts over the run. [MODEL]: time-weighted
        utilization; the gemm model already derates for tiles/setup/
        drain, so achieved MAC rate is the honest utilization.
        cell_cycles counts PE-cell cycles: FP8 does 2 MACs per cell-cycle
        (rate_mult=2) so 100% FP8 burns cells at the same rate as 100%
        BF16 — energy per cell-cycle is the physical quantity."""
        PowerModel = Sim._load_power()
        if pm is None:
            pm = PowerModel(freq=self.f / 1e9)
        t_total = max(self.te_t, self.dma_t) or 1e-12
        hbm_tbps = (self.hbm_bytes / t_total) / 1e12
        sram_tbps = (self.sram_bytes / t_total) / 1e12
        # machrate in CELL-CYCLES/s over the package peak cell rate
        peak_cell_cyc_s = 32 * 128 * 128 * self.f
        machrate = (self.cell_cycles / t_total) / peak_cell_cyc_s \
            if t_total > 0 and peak_cell_cyc_s else 0.0
        return pm.total(
            te_util=0.0,                       # machrate is the honest TE metric
            vec_util=0.15,                     # epilogue/scale ops run beside TE
            sram_tbps=sram_tbps,
            noc_util=min(1.0, sram_tbps / 221.0),
            hbm_tbps=hbm_tbps,
            nxl_util=0.05,
            macs_per_s=machrate * peak_cell_cyc_s,
        )

    def report(self, name):
        t = max(self.te_t, self.dma_t)
        tflops = self.flops / t / 1e12 if t > 0 else 0.0
        r = {"workload": name, "time_us": t * 1e6,
             "tflops_eff": tflops, "hbm_gb": self.hbm_bytes / 1e9,
             "gemms": self.gemm_count, "attns": self.attn_count,
             "insns": self.insn_count,
             "cache_hits": _GEMM_CACHE_HITS}
        # power/energy [MODEL: spec §27 budget, ESTIMATED]
        try:
            p = self.power_snapshot()
            r["avg_power_w"] = round(p["total"], 1)
            r["energy_j"] = round(p["total"] * t, 3)
            r["machrate"] = round(p["machrate"], 3)
            r["blocks_w"] = {k: round(v, 1) for k, v in p.items()
                             if k not in ("total", "machrate", "freq_ghz")}
        except Exception as e:                       # pragma: no cover
            r["power_model_error"] = f"{type(e).__name__}: {e}"
        return r

# --------------------------------------------------------------------------
# workloads (70B-class reference, single package, TP=1)
# --------------------------------------------------------------------------
def layer_ops(b_or_ctx, ctx_kv, decode, fmt_w=4, kv_elem=1):
    """Yield (kind, payload) for one transformer layer."""
    M = b_or_ctx
    yield ("gemm", (M, QKV_N70, HID70, fmt_w))                    # qkv
    yield ("attn", (M if decode else M, ctx_kv, HQ70, HKV70, not decode, kv_elem))
    yield ("gemm", (M, HID70, HID70, fmt_w))                      # o
    yield ("gemm", (M, FFN70, HID70, fmt_w))                      # gate
    yield ("gemm", (M, FFN70, HID70, fmt_w))                      # up
    yield ("gemm", (M, HID70, FFN70, fmt_w))                      # down


def run_llm(name, batch, ctx, layers, decode, fmt_w=4, kv_elem=1, compress=1.0):
    sim = Sim()
    M = batch if decode else batch * ctx      # prefill: all tokens at once
    for _ in range(layers):
        for kind, p in layer_ops(M, ctx, decode, fmt_w, kv_elem):
            if kind == "gemm":
                M_, N_, K_, fmt = p
                t, fl, byts, _ = gemm_seconds(M_, N_, K_, fmt, sim.f, compress)
                sim.te_t += t
                sim.flops += fl
                sim.hbm_bytes += byts
                sim.gemm_count += 1
                sim.macs += M_ * N_ * K_                     # power telemetry
                sim.cell_cycles += M_ * N_ * K_ / FMT_RATE[fmt]
                sim.sram_bytes += (M_ * K_ + K_ * N_) * FMT_ELEM[fmt] / compress
            else:
                cq, ckv, hq, hkv, causal, kv_e = p
                t, fl, tr = attn_seconds(cq, ckv, hq, hkv, D70,
                                          elem=kv_e, causal=causal, f=sim.f)
                if compress != 1.0:
                    # compressed KV traffic (production §8.3): roofline
                    # term recomputed on reduced traffic
                    tr = tr / compress
                    t = max(t, tr / (HBM_BW * EFF_MIXED))
                sim.te_t += t
                sim.flops += fl
                sim.hbm_bytes += tr
                sim.attn_count += 1
                sim.macs += fl / 2                            # power telemetry
                sim.cell_cycles += fl / 2                    # attn at BF16 rate
                sim.sram_bytes += tr
    t = max(sim.te_t, sim.dma_t)
    r = sim.report(name)
    if decode:
        r["tok_s"] = batch / t
        r["ms_per_token"] = t * 1e3 / batch
        # energy per generated token [MODEL §27] — the power-axis headline
        if "energy_j" in r:
            r["uj_per_token"] = r["energy_j"] * 1e6 / batch
            r["tok_s_per_w"] = batch / t / r["avg_power_w"]
    else:
        r["tok_s"] = batch * ctx / t
        if "energy_j" in r:
            r["uj_per_token"] = r["energy_j"] * 1e6 / (batch * ctx)
    return r


def gemm_sweep():
    out = []
    shapes = [(4096, 8192, 8192, 0), (1, 8192, 8192, 4),
              (64, 8192, 8192, 4), (8192, 28672, 8192, 0),
              (128, 128, 128, 0)]
    for M, N, K, fmt in shapes:
        t, fl, byts, brk = gemm_seconds(M, N, K, fmt)
        out.append({"shape": f"{M}x{N}x{K}", "fmt": FMT_NAME[fmt],
                    "us": t * 1e6, "tflops": fl / t / 1e12,
                    "oi": fl / byts, "tiles_per_ncc": brk["per_ncc"]})
    return out


# --------------------------------------------------------------------------
# T1 cross-check
# --------------------------------------------------------------------------
def t1_crosscheck():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "t1"))
    import nexus_roofline as t1

    fails = 0
    # decode b=1, FP8 weights, FP8 KV, ctx 8K
    r2 = run_llm("decode_b1", 1, 8192, L70, True, fmt_w=4)
    params = L70 * (HID70 * QKV_N70 + HID70 * HID70
                    + 3 * HID70 * FFN70) / 1e9          # ~68.4 B
    t1_toks, binding = t1.decode_aggregate(params, 1.0, 1.0, 8192, 1)
    dev = abs(r2["tok_s"] - t1_toks) / t1_toks
    ok = dev <= 0.25
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] decode b=1 ctx=8K: "
          f"T2 {r2['tok_s']:.1f} tok/s vs T1 {t1_toks:.1f} tok/s "
          f"({binding}-bound, dev {dev*100:.1f}%)")

    # prefill 8K @ MFU-equivalent
    rp = run_llm("prefill_8k", 1, 8192, L70, False, fmt_w=0)
    t1_s = t1.prefill_seconds(params, 8192, 1.0, "bf16")   # MFU=1.0 upper bound
    ok = rp["time_us"] * 1e-6 >= t1_s * 0.95                # cannot beat roof
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] prefill 8K: T2 {rp['time_us']/1e6:.2f} s "
          f">= T1 roofline floor {t1_s:.2f} s; T2 MFU "
          f"{2*params*1e9*8192/(rp['time_us']*1e-6)/t1.peak('bf16')*100:.0f}%")
    return fails


# --------------------------------------------------------------------------
def selftest():
    fails = t1_crosscheck()
    # Power-model checks [MODEL §27]: the model must (a) import from any
    # calling context, (b) stay inside TDP at worst case, (c) produce the
    # physical ordering idle < decode < prefill < TDP on real workloads.
    PowerModel = Sim._load_power()
    pm = PowerModel()
    worst = pm.total(te_util=1.0, vec_util=1.0, sram_tbps=221.0,
                    noc_util=1.0, hbm_tbps=9.83, nxl_util=1.0,
                    macs_per_s=32 * 128 * 128 * 1.55e9)
    ok = worst["total"] <= 1200.0 * 1.10
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] power worst-case {worst['total']:.0f} W "
          f"<= TDP+10% (1320 W)")

    for wl, batch, dec in [("decode_b1", 1, True), ("prefill_8k", 1, False)]:
        r = run_llm(wl, batch, 8192, L70, dec)
        ok = ("avg_power_w" in r and 100.0 < r["avg_power_w"] < 1200.0
              and r.get("energy_j", 0) > 0)
        fails += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] power model on {wl}: "
              f"{r.get('avg_power_w', '?')} W avg, {r.get('energy_j', 0):.2f} J, "
              f"machrate {r.get('machrate', '?')}")
    rd = run_llm("decode_b1", 1, 8192, L70, True)
    rp = run_llm("prefill_8k", 1, 8192, L70, False)
    ok = rd["avg_power_w"] < rp["avg_power_w"]          # decode is BW-bound
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] ordering decode ({rd['avg_power_w']} W) "
          f"< prefill ({rp['avg_power_w']} W)")

    # NXT1 round-trip: emit a tiny task, load, execute.
    # Group-list convention (same as td64_walker RTL): group_next == 0 ends
    # the chain, so index 0 is only ever a list head, never a link target.
    tds = [pack_td64(base=0x1000, m=4096, n=8192, k=8192, fmt_a=0,
                     group_next=1),
           pack_td64(base=0x2000, m=4096, n=8192, k=8192, fmt_a=0,
                     group_next=0)]
    insns = [enc_d(length=255, grp=0),
             enc_t(OP_MMAG, td_a=0, grp=0, acc=0),
             enc_y(count=1, grp=0)]
    os.makedirs("/tmp/nexus_t2", exist_ok=True)
    p = write_nxt("/tmp/nexus_t2/rt.nxt", tds, insns,
                  sram_footprint=212992, acc_tiles_mask=0x3, engine_mask=0x3)
    task = load_nxt(p)
    ok = task["tds"][0]["M"] == 4096 and task["tds"][1]["group_next"] == 0 \
        and len(task["insns"]) == 3 and task["sram"] == 212992
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] NXT1 round-trip "
          f"(header + {len(task['tds'])} TD64 + {len(task['insns'])} insns)")
    sim = Sim()
    t = sim.run(task)
    ok = t > 0 and sim.gemm_count == 2
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] NXT1 execute: 2-group mma.group, "
          f"t={t*1e6:.1f} us, {sim.gemm_count} GEMMs walked")
    print("-" * 60)
    print(f"T2 selftest: {'ALL PASS' if fails == 0 else str(fails)+' FAILURES'}")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload",
                    default="decode_b1")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    w = args.workload
    if w.startswith("run:"):
        task = load_nxt(w[4:])
        sim = Sim()
        sim.run(task)
        r = sim.report(os.path.basename(w[4:]))
    elif w == "decode_b1":
        r = run_llm(w, 1, 8192, L70, True)
    elif w == "decode_b64":
        r = run_llm(w, 64, 8192, L70, True)
    elif w == "prefill_8k":
        r = run_llm(w, 1, 8192, L70, False)
    elif w == "gemm_sweep":
        r = gemm_sweep()
    else:
        ap.error(f"unknown workload {w}")

    if args.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"== {w} [ESTIMATED, T2 cycle-approximate] ==")
        if isinstance(r, list):
            for x in r:
                print(f"  {x['shape']:<16} {x['fmt']:<8} "
                      f"{x['us']:>9.2f} us  {x['tflops']:>8.1f} TF  "
                      f"OI={x['oi']:>7.1f}  tiles/ncc={x['tiles_per_ncc']}")
        else:
            for k, v in r.items():
                print(f"  {k:<14} {v:.4g}" if isinstance(v, float)
                      else f"  {k:<14} {v}")


if __name__ == "__main__":
    main()
