# NEXUS Simulator

Tiered simulation strategy (spec §23):

| Tier | Location | Status |
|---|---|---|
| T1 analytic roofline model | `t1/nexus_roofline.py` | **running — 29/29 spec checks pass** |
| T2 cycle-approximate (SystemC/Python) | — | planned |
| T3 cycle-accurate (RTL sim) | see `../verification/` | `te_array` TB passing under Icarus Verilog |
| T4 emulation | — | post-RTL-freeze |

## T1 usage

```bash
python3 simulator/t1/nexus_roofline.py            # cross-check spec numbers
python3 simulator/t1/nexus_roofline.py --json r.json
```

T1 re-derives every `[THEORETICAL]` headline number (peaks, HBM bandwidth, roofline
knees, KV capacity, decode/prefill projections, scaling efficiency) from the X1 design
constants and **fails the run** if the spec document drifts from the model. It already
caught and corrected 5 projection errors in spec v1.0 (§13.5, §26.3).
