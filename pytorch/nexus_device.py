"""
NEXUS PyTorch backend — torch.device("nexus") stub (spec §20)
Eager op library + torch.compile path. Wraps compiler/nexus_graph + runtime/nxt1.
"""
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from compiler.nexus_graph import Graph, Op, compile_graph, emit_nxt
from runtime.nxt1 import load_nxt

class NexusDevice:
    """Maps torch.device("nexus") → NCC 0..31 via Global Scheduler."""
    def __init__(self, idx=0):
        self.idx = idx
        self.name = f"nexus:{idx}"
    def __repr__(self): return self.name

def compile_torch_graph(torch_graph, out="/tmp/torch.nxt"):
    """Lower torch FX graph → nexus.graph → NXT1. Stub: handles Linear -> GEMM."""
    g = Graph("torch_lowered")
    x = g.add(Op("input","x"))
    # Example: single linear as GEMM
    g.add(Op("gemm","linear",M=4096,N=8192,K=8192),(x,))
    compile_graph(g, verbose=False, autotune=True)
    emit_nxt(g, out)
    return out

def eager_matmul(a,b):
    """Dispatch to TE via NXT1 if torch not available -> fallback to T2 sim."""
    if HAS_TORCH:
        return torch.matmul(a,b)
    # fallback: use T2 gemm model
    import simulator.t2.nexus_sim as t2
    t,fl,_,_ = t2.gemm_seconds(a.shape[0], b.shape[1], a.shape[1])
    return {"t_us": t*1e6, "flops": fl}
