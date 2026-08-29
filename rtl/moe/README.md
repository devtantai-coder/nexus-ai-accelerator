# moe — RTL

Mixture-of-Experts fast path (spec §7).

| File | Function | Status |
|---|---|---|
| `td64_walker.sv` | TD64 group-list walker: fetches 512-bit descriptors through a req/ack port, emits them on a **valid/ready** stream (out_valid holds until out_ready — the TE may be busy draining the previous group), follows `group_next` (TD64 bits [63:48]) until null; MAX_GROUPS guard trips `err` on over-long chains and cycles. One `mma.group` launches a whole expert list with zero scalar intervention (§7.3). | **RTL v0 — simulated PASS** (chain walk, single descriptor, cycle guard, backpressure in `tb_group_exec`) |
| `moe_router.sv` | top-k gating + expert histogram + TD64 list build (bitonic k≤8, E≤512) | **RTL v0 — stub** |
| `capacity_smooth.sv` | token-capacity balancer (§7.4) | **RTL v0 stub** |

Run: see `verification/README.md` (`tb_td64_walker.sv`, and the system-level
`tb_group_exec.sv` where the walker drives `te_array` through a 2-group chain
end-to-end).
