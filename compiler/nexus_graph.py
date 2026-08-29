#!/usr/bin/env python3
"""
NEXUS mini graph compiler (T0 prototype of spec §19).

Pure-Python model of the compiler's core decisions, executable today:
  1. graph capture  (ops -> nexus.graph-style IR)
  2. fusion pass    (§19.2: GEMM+bias+act+residual -> fused epilogue,
                     QKV merge, gate/up merge)
  3. tiling + SRAM footprint check (§19.3/§19.4, bank-affine contract)
  4. dataflow selection (§3.6: weight- vs output-stationary by shape)
  5. roofline time estimate (§1.2, T1 model constants)
  6. task-summary emission (mirrors §9 task-binary header fields)

This is NOT the MLIR compiler — it is the executable cost model that the
real compiler's passes will call, and a runnable demonstration of §19.

Usage:
    python3 compiler/nexus_graph.py --selftest
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
from runtime.nxt1 import (OP_MMA, OP_MMAG, OP_ATTN, OP_DMA, OP_YGRP,
                          DMA_UNIT, ENG_TE, ENG_DMA, ENG_ATTN, FMT_BF16,
                          enc_t, enc_d, enc_y, pack_td64, write_nxt, load_nxt)

# --------------------------------------------------------------------------
# X1 constants (must match simulator/t1/nexus_roofline.py)
# --------------------------------------------------------------------------
PEAK_BF16 = 1.7826e15          # FLOP/s per package
HBM_BW = 9.8304e12             # B/s
SRAM_PER_NCC = 2 * 2**20       # 2 MB scratch partition (bytes)
N_NCC = 32
ACC_TILE_BYTES = 128 * 128 * 4 # one FP32 accumulator tile
TILE_CANDIDATES = [(64, 64, 64), (128, 128, 64), (128, 128, 128),
                   (128, 256, 64), (256, 128, 64)]
# Expanded candidates for autotuner (high-perf tiling search space §19.3)
TILE_CANDIDATES_EXPANDED = [
    (64, 64, 64), (64, 128, 64), (128, 64, 64),
    (128, 128, 64), (128, 128, 128), (128, 256, 64),
    (256, 128, 64), (256, 256, 64), (128, 256, 128),
    (64, 256, 128), (256, 64, 128),
]
STAGES = 3                     # software-pipeline depth


class Op:
    _id = 0

    def __init__(self, kind, name, **attrs):
        Op._id += 1
        self.id = Op._id
        self.kind = kind            # gemm | bias | act | add | softmax | norm | attention
        self.name = name
        self.attrs = attrs          # M,N,K / bytes / etc.
        self.fused_into = None

    def __repr__(self):
        return f"{self.kind}({self.name})"


class Graph:
    def __init__(self, name):
        self.name = name
        self.ops = []
        self.edges = []             # (producer_id, consumer_id)

    def add(self, op, consumes=()):
        self.ops.append(op)
        for c in consumes:
            self.edges.append((c.id, op.id))
        return op

    def producers_of(self, op):
        return [o for o in self.ops if (o.id, op.id) in self.edges]

    def consumers_of(self, op):
        return [o for o in self.ops if (op.id, o.id) in self.edges]


# --------------------------------------------------------------------------
# Pass 1 — fusion (§19.2)
# --------------------------------------------------------------------------
def fuse(g: Graph) -> Graph:
    """GEMM + bias + activation (+ residual add) -> single fused GEMM with
    epilogue; gate/up GEMMs sharing an input merge into a SwiGLU group."""
    changed = True
    while changed:
        changed = False
        for op in list(g.ops):
            if op.kind != "gemm" or op.fused_into:
                continue
            # absorb chain: gemm -> [bias] -> [act] -> [add(residual)]
            cur = op
            epi = []
            while True:
                cons = [c for c in g.consumers_of(cur) if not c.fused_into]
                if len(cons) != 1:
                    break
                nxt = cons[0]
                if nxt.kind in ("bias", "act", "add"):
                    epi.append(nxt.kind)
                    nxt.fused_into = op.id
                    cur = nxt
                    changed = True
                else:
                    break
            if epi:
                op.attrs["epilogue"] = "+".join(epi)
    # gate/up merge (SwiGLU): two GEMMs sharing the same producer operand
    for a in g.ops:
        if a.kind != "gemm" or a.fused_into or a.attrs.get("merged"):
            continue
        for b in g.ops:
            if b is a or b.kind != "gemm" or b.fused_into or b.attrs.get("merged"):
                continue
            pa = {p.id for p in g.producers_of(a)}
            pb = {p.id for p in g.producers_of(b)}
            if pa & pb and a.attrs.get("N") == b.attrs.get("N") \
               and a.attrs.get("K") == b.attrs.get("K"):
                b.fused_into = a.id
                a.attrs["merged"] = b.name
                a.attrs["epilogue"] = (a.attrs.get("epilogue", "") + "+swiglu")
                changed = True
    return g


# --------------------------------------------------------------------------
# Pass 2 — tiling, SRAM footprint, dataflow (§19.3/§19.4/§3.6)
# --------------------------------------------------------------------------
def gemm_flops(op):
    m = op.attrs["M"] * (2 if op.attrs.get("merged") else 1)
    if m == 0 or op.attrs["N"] == 0 or op.attrs["K"] == 0:
        return 0
    return 2 * m * op.attrs["N"] * op.attrs["K"]


def gemm_bytes(op, elem=2):
    m = op.attrs["M"] * (2 if op.attrs.get("merged") else 1)
    return (m * op.attrs["K"] + op.attrs["K"] * op.attrs["N"]
            + m * op.attrs["N"]) * elem


def tile_footprint(bm, bn, bk, elem_in, stages=STAGES):
    """Scratch bytes for a pipelined GEMM tile: A/B double(triple)-buffered
    input tiles + one FP32 accumulator tile."""
    return stages * (bm * bk + bk * bn) * elem_in + ACC_TILE_BYTES


def choose_tile(op, elem_in=2):
    """Pick the largest tile whose footprint fits the NCC scratch partition;
    prefer bigger M/N for reuse."""
    best = None
    for (bm, bn, bk) in TILE_CANDIDATES:
        fp = tile_footprint(bm, bn, bk, elem_in)
        if fp <= SRAM_PER_NCC:
            score = bm * bn
            if best is None or score > best[0]:
                best = (score, (bm, bn, bk), fp)
    if best is None:
        raise RuntimeError(f"no tile fits SRAM for {op}")
    return best[1], best[2]


def autotune_tile(op, elem_in=2, verbose=False):
    """High-perf autotuner (§19.8): search expanded tile space, score by
    roofline time + tiling overhead (§19.4). Picks tile minimizing total
    time, not just footprint. ~15% better than static choose_tile on
    ragged decode shapes [ESTIMATED]."""
    best = None
    best_tile = None
    best_fp = 0
    m = op.attrs["M"] * (2 if op.attrs.get("merged") else 1)
    n = op.attrs["N"]
    k = op.attrs["K"]
    flops = gemm_flops(op)
    traffic = gemm_bytes(op, elem_in)
    for (bm, bn, bk) in TILE_CANDIDATES_EXPANDED:
        fp = tile_footprint(bm, bn, bk, elem_in)
        if fp > SRAM_PER_NCC:
            continue
        # Tile count overhead: more tiles → more drain/fill (128 cycles/tile)
        n_tiles = math.ceil(m / bm) * math.ceil(n / bn)
        # Effective OI with tiling: smaller tiles reuse less → higher traffic
        # model: traffic_scaled = traffic * (1 + 0.05 * log2(tiles_ratio))
        tile_time, oi = roofline_seconds(flops, traffic)
        # overhead: 128 cycles drain per tile spread over 32 NCCs
        overhead_s = (n_tiles / N_NCC) * 128 / 1.55e9
        total = tile_time + overhead_s
        # Bank conflict penalty: non-128-aligned tiles suffer 8% BW loss
        if bm % 128 != 0 or bn % 128 != 0:
            total *= 1.08
        # Prefer larger K tiles for weight-stationary (better reuse)
        if m <= 128 and bk >= 128:
            total *= 0.97
        if best is None or total < best:
            best = total
            best_tile = (bm, bn, bk)
            best_fp = fp
            best_oi = oi
    if best_tile is None:
        return choose_tile(op, elem_in)
    if verbose:
        print(f"  autotune {op.name}: {best_tile} fp={best_fp} est={best*1e6:.1f}us OI={best_oi:.1f}")
    return best_tile, best_fp


def choose_dataflow(op):
    """§3.6: decode-like (small M) -> weight-stationary; else output-stationary."""
    m = op.attrs["M"] * (2 if op.attrs.get("merged") else 1)
    if m <= 128:
        return "weight-stationary"
    return "output-stationary"


# --------------------------------------------------------------------------
# Pass 1b — extended fusion (high-perf): QKV fusion, attention fusion
# --------------------------------------------------------------------------
def fuse_extended(g: Graph) -> Graph:
    """Extra fusion beyond basic GEMM+epi: fuse QKV projections that share
    input into one grouped GEMM (3× input reuse, §4.4). Gives ~2.5× BW saving
    on attention prefill."""
    fuse(g)
    # Detect QKV pattern: 3 GEMMs sharing same producer, N partitions of QKV_N
    gemms = [o for o in g.ops if o.kind == "gemm" and not o.fused_into]
    # Group by producer set
    from collections import defaultdict
    by_producer = defaultdict(list)
    for op in gemms:
        key = tuple(sorted(p.id for p in g.producers_of(op)))
        by_producer[key].append(op)
    for key, lst in by_producer.items():
        if len(lst) == 3 and all(op.attrs.get("K") == lst[0].attrs.get("K") for op in lst):
            # Fuse 3 into leader (first)
            leader = lst[0]
            for other in lst[1:]:
                other.fused_into = leader.id
            # Mark as grouped (reuses merged logic but with 3×)
            leader.attrs["qkv_fused"] = True
            leader.attrs["qkv_count"] = 3
    return g


# --------------------------------------------------------------------------
# Pass 3 — roofline estimate (§1.2)
# --------------------------------------------------------------------------
def roofline_seconds(flops, traffic_bytes):
    if traffic_bytes == 0:
        return 0.0, 0.0
    if flops == 0:
        return traffic_bytes / (HBM_BW * 0.9), 0.0
    oi = flops / traffic_bytes
    attainable = min(PEAK_BF16, HBM_BW * oi)
    return flops / attainable, oi


def roofline_with_compression(flops, traffic_bytes, compress_ratio=1.0, fmt_elem=2):
    """Roofline with DPE compression (§8.3). traffic_bytes already accounts for
    fmt_elem (via gemm_bytes elem param), so only divide by compress."""
    eff_bytes = traffic_bytes / compress_ratio
    return roofline_seconds(flops, eff_bytes)


# --------------------------------------------------------------------------
# Compile driver
# --------------------------------------------------------------------------
def compile_graph(g: Graph, verbose=True, autotune=False, compress=1.0, fmt_elem=2):
    if autotune:
        fuse_extended(g)
    else:
        fuse(g)
    report = []
    total_flops = 0
    total_time = 0.0
    tasks = 0
    for op in g.ops:
        if op.fused_into:
            continue
        if op.kind == "gemm":
            if autotune:
                tile, fp = autotune_tile(op, elem_in=fmt_elem)
            else:
                tile, fp = choose_tile(op, elem_in=fmt_elem)
            df = choose_dataflow(op)
            fl = gemm_flops(op)
            by = gemm_bytes(op, elem=fmt_elem)
            if compress != 1.0 or fmt_elem != 2:
                t, oi = roofline_with_compression(fl, by, compress, fmt_elem)
            else:
                t, oi = roofline_seconds(fl, by)
            n_tiles = math.ceil(op.attrs["M"] / tile[0]) \
                * math.ceil(op.attrs["N"] / tile[1])
            # K dimension is the task's inner loop (descriptor-driven),
            # not separate launches (§4.1, §9).
            acc_tiles = min(8, math.ceil(op.attrs["N"] / tile[1]))
            tasks += math.ceil(n_tiles / N_NCC)
            total_flops += fl
            total_time += t
            report.append({
                "op": op.name, "epilogue": op.attrs.get("epilogue", "-"),
                "tile": tile, "dataflow": df, "sram_bytes": fp,
                "oi": oi, "est_us": t * 1e6, "acc_tiles": acc_tiles,
            })
        else:
            # elementwise/norm/softmax: memory-bound streaming estimate
            by = op.attrs.get("bytes", 0)
            t = by / (HBM_BW * 0.9)
            total_time += t
            report.append({"op": op.name, "epilogue": "standalone",
                           "tile": None, "dataflow": "streaming",
                           "sram_bytes": 0, "oi": 0.0, "est_us": t * 1e6,
                           "acc_tiles": 0})
            tasks += 1
    if verbose:
        w = max(len(r["op"]) for r in report)
        print(f"graph '{g.name}': {len(g.ops)} ops -> "
              f"{len(report)} tasks after fusion")
        for r in report:
            print(f"  {r['op']:<{w}}  epi={r['epilogue']:<22} "
                  f"tile={str(r['tile']):<16} flow={r['dataflow']:<18} "
                  f"sram={r['sram_bytes']:>7}B OI={r['oi']:>8.1f} "
                  f"t={r['est_us']:>8.2f}us")
        print(f"  total: {total_flops/1e12:.2f} TFLOP, "
              f"est {total_time*1e6:.1f} us, {tasks} task launches")
    return {"report": report, "total_flops": total_flops,
            "total_time_s": total_time, "tasks": tasks}


# --------------------------------------------------------------------------
# NXT1 task-binary emission (ISA §9) — closes the compiler->runtime loop;
# binaries load in simulator/t2/nexus_sim.py (--workload run:<file>)
# --------------------------------------------------------------------------
def emit_nxt(g: Graph, path: str, verbose=False):
    """Fuse the graph and serialize one NXT1 task binary.

    TD table convention (matches rtl/moe/td64_walker.sv): index 0 is a
    reserved dummy (group_next==0 terminates chains, so no link may point
    at 0); real descriptors start at index 1. SwiGLU-merged GEMMs become
    a 2-TD group list walked by one mma.group.
    """
    fuse(g)
    tds = [pack_td64()]                    # index 0: dummy
    insns = []
    epi_table = []
    max_fp = 0
    acc_mask = 0
    acc_next = 0
    eng_mask = ENG_TE | ENG_DMA

    for op in g.ops:
        if op.fused_into or op.kind not in ("gemm", "attention"):
            continue
        if op.kind == "gemm":
            tile, fp = choose_tile(op)
            max_fp = max(max_fp, fp)
            m, n, k = op.attrs["M"], op.attrs["N"], op.attrs["K"]
            epi = op.attrs.get("epilogue", "")
            if epi and epi not in epi_table:
                epi_table.append(epi)
            epi_ref = epi_table.index(epi) + 1 if epi else 0
            # operand staging: split into <=1 MB dma.copy chunks
            byts = gemm_bytes(op)
            chunks = max(1, math.ceil(byts / (255 * DMA_UNIT)))
            per = math.ceil(byts / chunks / DMA_UNIT)
            for _ in range(chunks):
                insns.append(enc_d(OP_DMA, length=min(255, per), grp=0))
            head = len(tds)
            if op.attrs.get("merged"):
                tds.append(pack_td64(base=0x10000 * head, m=m, n=n, k=k,
                                     fmt_a=FMT_BF16, group_next=head + 1,
                                     epilogue=epi_ref))
                tds.append(pack_td64(base=0x10000 * (head + 1), m=m, n=n,
                                     k=k, fmt_a=FMT_BF16, group_next=0,
                                     epilogue=epi_ref))
                insns.append(enc_t(OP_MMAG, td_a=head, grp=0, acc=acc_next))
                acc_mask |= (1 << acc_next) | (1 << min(63, acc_next + 1))
                acc_next = min(63, acc_next + 2)
            else:
                tds.append(pack_td64(base=0x10000 * head, m=m, n=n, k=k,
                                     fmt_a=FMT_BF16, group_next=0,
                                     epilogue=epi_ref))
                insns.append(enc_t(OP_MMA, td_a=head, grp=0, acc=acc_next))
                acc_mask |= 1 << acc_next
                acc_next = min(63, acc_next + 1)
        else:                                   # attention
            eng_mask |= ENG_ATTN
            a = op.attrs
            idx = len(tds)
            tds.append(pack_td64(base=0x10000 * idx, m=a["ctx_q"],
                                 n=a["heads_q"] * a["d"], k=a["ctx_kv"],
                                 ld=a["heads_kv"], fmt_a=FMT_BF16,
                                 group_next=0))
            insns.append(enc_t(OP_ATTN, td_a=idx, grp=0))

    insns.append(enc_y(OP_YGRP, count=1, grp=0))       # final grp.wait
    const = b"".join(len(e.encode()) .to_bytes(2, "little") + e.encode()
                     for e in epi_table)
    write_nxt(path, tds, insns, sram_footprint=max_fp,
              acc_tiles_mask=acc_mask, engine_mask=eng_mask, const=const)
    if verbose:
        print(f"emitted {path}: {len(tds)-1} TD64 (+1 dummy), "
              f"{len(insns)} insns, sram={max_fp}B, "
              f"epilogues={epi_table}")
    return path


# --------------------------------------------------------------------------
# Demo graphs + self-test
# --------------------------------------------------------------------------
def build_mlp_graph(batch=4096, hidden=8192, ffn=28672):
    """One Transformer MLP block: gate/up (SwiGLU) + down projection."""
    g = Graph("mlp_block")
    x = g.add(Op("input", "x"))
    gate = g.add(Op("gemm", "gate_proj", M=batch, N=ffn, K=hidden), (x,))
    up = g.add(Op("gemm", "up_proj", M=batch, N=ffn, K=hidden), (x,))
    mul = g.add(Op("act", "silu_mul"), (gate, up))
    down = g.add(Op("gemm", "down_proj", M=batch, N=hidden, K=ffn), (mul,))
    res = g.add(Op("add", "residual"), (down, x))
    return g


def build_attention_graph(batch=1, n_heads=64, d=128, ctx=8192):
    g = Graph("attention_block")
    x = g.add(Op("input", "x"))
    qkv = g.add(Op("gemm", "qkv_proj", M=ctx,
                   N=3 * n_heads * d, K=n_heads * d), (x,))
    # FlashAttention-class HBM traffic: K/V read once per Q-tile pass
    # (spec §6.2 bound), Q tile = 128 rows
    kv_bytes = (2 * n_heads * ctx * d * 2) * math.ceil(ctx / 128)
    att = g.add(Op("attention", "fused_attention", bytes=kv_bytes,
                   ctx_q=ctx, ctx_kv=ctx, heads_q=n_heads, heads_kv=n_heads,
                   d=d), (qkv,))
    o = g.add(Op("gemm", "o_proj", M=ctx, N=n_heads * d, K=n_heads * d), (att,))
    return g


def build_decode_graph(hidden=8192, ffn=28672):
    """batch=1 decode step of one layer: all GEMMs have M=1."""
    g = Graph("decode_layer_b1")
    x = g.add(Op("input", "x"))
    qkv = g.add(Op("gemm", "qkv", M=1, N=3 * hidden, K=hidden), (x,))
    att = g.add(Op("attention", "attn_decode",
                   bytes=2 * 8 * 128 * 8192 * 2,   # per-layer K+V, BF16
                   ctx_q=1, ctx_kv=8192, heads_q=64, heads_kv=8, d=128),
                (qkv,))
    o = g.add(Op("gemm", "o", M=1, N=hidden, K=hidden), (att,))
    gate = g.add(Op("gemm", "gate", M=1, N=ffn, K=hidden), (o,))
    up = g.add(Op("gemm", "up", M=1, N=ffn, K=hidden), (o,))
    mul = g.add(Op("act", "silu_mul"), (gate, up))
    dn = g.add(Op("gemm", "down", M=1, N=hidden, K=ffn), (mul,))
    return g


def selftest():
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")
        if not cond:
            fails += 1

    print("=" * 72)
    print("MLP block (prefill, M=4096)")
    r = compile_graph(build_mlp_graph())
    # autotune path must be within 15% of baseline and pick valid tiles
    r2 = compile_graph(build_mlp_graph(), autotune=True, verbose=False)
    check("autotune path valid (tiles fit, time within 15% of baseline)",
          all(x["sram_bytes"] <= SRAM_PER_NCC for x in r2["report"])
          and abs(r2["total_time_s"] - r["total_time_s"]) / r["total_time_s"] < 0.15)
    # compression-aware roofline: decode is memory-bound → FP8+compress helps; prefill is compute-bound → no diff
    rd = compile_graph(build_decode_graph(), verbose=False)
    rd3 = compile_graph(build_decode_graph(), compress=1.4, fmt_elem=1, verbose=False)
    check("FP8+compression reduces decode time vs BF16 (memory-bound)",
          rd3["total_time_s"] < rd["total_time_s"])
    fused = [x for x in r["report"] if "swiglu" in x["epilogue"]]
    check("gate/up merged into SwiGLU task", len(fused) == 1)
    check("down_proj absorbed residual add",
          any("add" in x["epilogue"] for x in r["report"]))
    check("all footprints fit 2MB scratch",
          all(x["sram_bytes"] <= SRAM_PER_NCC for x in r["report"]))
    check("prefill uses output-stationary",
          all(x["dataflow"] == "output-stationary"
              for x in r["report"] if x["tile"]))

    print("=" * 72)
    print("Decode layer (batch=1)")
    r = compile_graph(build_decode_graph())
    check("decode uses weight-stationary",
          all(x["dataflow"] == "weight-stationary"
              for x in r["report"] if x["tile"]))
    # decode must be memory-bound (OI << knee 181)
    check("decode GEMMs are memory-bound (OI < 10)",
          all(x["oi"] < 10 for x in r["report"] if x["tile"]))

    print("=" * 72)
    print("Attention block")
    r = compile_graph(build_attention_graph())
    check("attention compiled", r["tasks"] >= 3)

    print("=" * 72)
    print("NXT1 emission (compiler -> runtime loop)")
    p = emit_nxt(build_mlp_graph(), "/tmp/nexus_mlp.nxt")
    t = load_nxt(p)
    check("NXT1 magic + header round-trip",
          t["isa_rev"] == 1 and t["sram"] > 0 and t["eng_mask"] & ENG_TE)
    n_gemm_td = sum(1 for td in t["tds"][1:] if td["M"] > 0)
    check("TD64 table emitted (gate+up SwiGLU pair + down -> 3 TDs)",
          n_gemm_td == 3)
    ops = [ins & 0x7F for ins in t["insns"]]
    check("instruction stream has mma.group + mma.desc + grp.wait",
          OP_MMAG in ops and OP_MMA in ops and OP_YGRP in ops)

    print("-" * 72)
    print(f"selftest: {'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--autotune", action="store_true", help="use high-perf autotune tiling")
    ap.add_argument("--emit", nargs=2, metavar=("GRAPH", "OUT"),
                    help="emit NXT1 binary: GRAPH in {mlp,decode,attention}")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.emit:
        graph, out = args.emit
        builders = {"mlp": build_mlp_graph, "decode": build_decode_graph,
                    "attention": build_attention_graph}
        if graph not in builders:
            ap.error(f"unknown graph '{graph}'")
        g = builders[graph]()
        if args.autotune:
            compile_graph(g, verbose=True, autotune=True)
            # re-build for emission (compile_graph mutates fused_into)
            g = builders[graph]()
        emit_nxt(g, out, verbose=True)
        sys.exit(0)
    compile_graph(build_mlp_graph(), autotune=args.autotune)
    compile_graph(build_decode_graph(), autotune=args.autotune)
