# runtime — NEXUS task runtime

Host-side runtime for NXT1 task binaries (ISA §9).

| File | Role | Status |
|---|---|---|
| `nxt1.py` | NXT1 codec: header/TD64/instruction pack & unpack, writer, loader, minimal disassembler. Shared by the compiler (`compiler/nexus_graph.py --emit`) and the T2 simulator (`simulator/t2/nexus_sim.py --workload run:<file>`). | **running** — round-trip tested in both selftests |

## Conventions (ISA leaves these fields' units open — recorded here, the
codec is the single source)

* `dma.copy` len field `[27:20]`: count of 4 KB units (max 1 MB per copy).
* `OP-Y-GRP` (0x60): `count[24]==1` → `grp.wait`, `==0` → `grp.commit`.
* `attn.fwd` TD64: `M=ctx_q`, `N=heads_q*d`, `K=ctx_kv`, `ld=heads_kv`.
* Group lists: `group_next==0` ends the chain; index 0 may be a list head
  but never a link target (matches `rtl/moe/td64_walker.sv`).
* v1.0 erratum 1 applied: T-type `sub` at `[31:25]` (see isa/nexus_isa_v1.md).

## What is still missing

Loader/dispatcher for real hardware queues, multi-task admission (§18),
KV page-table management (§13.5), collective launch (§16). The Python codec
is the reference those components build against.
