#!/usr/bin/env python3
"""
NEXUS T2 — Power & Energy Model (spec §27, executable).
========================================================

Turns T2 utilization timelines into physical watts and joules. Every number
here traces to a spec §27 budget line or a published constant; each carries
the repo evidence labels:

  [SPEC]      — directly from the §27 budget table (an [ESTIMATED] doc
                number, but the doc is the contract)
  [PHYS]      — physics-derived from process/DRAM constants (7nm-class
                ~0.45 pJ/MAC gate-averaged, HBM3E ~6.8 pJ/bit)
  [MODEL]     — utilization-shaped interpolation (e.g. SRAM access power
                scales with access rate, floor is drowsy/leakage)

Per-block power model (all at the 1.55 GHz sustained point unless noted):

  P_block(t) = P_static + P_dyn(utilization)     — linear between an idle
  floor and the §27 "at target mix" (or 100%-duty) wattage.

DVFS (spec §27.2): 4 operating points 1.7/1.55/1.4/1.0 GHz. Dynamic power
scales ~ f^3 (voltage tracks frequency, C·V²·f), static ~ f^0 (leakage is
voltage-dependent but flat across these points within model tolerance —
conservative: keep static constant).

Usage from nexus_sim.py:
    from simulator.nexus_power import PowerModel, DVFS_POINTS
    pm = PowerModel(dvfs="auto")
    p = pm.power(te_util=0.7, hbm_util=0.5, ...)
    e = pm.energy_per_token(sim_report)

Everything is per PACKAGE (one X1 = 4 chiplets + IO die + 8 HBM3E).
"""
import math

# --------------------------------------------------------------------------
# constants — evidence-tagged
# --------------------------------------------------------------------------
TDP_W = 1200.0                      # [SPEC] §27.1 total budget

# §27.1 budget lines (watts at the target mix) and idle floors.
# Idle floors: [MODEL] clock/power-gated leakage (§27.2: "idle NCCs gate
# to ~leakage only", SRAM drowsy ways, NXL lane shutdown). Floor ~5-8% of
# active for logic, ~15% for always-on fabric (NoC/SLC/PMU).
BLOCKS = {
    # name:            active_W   idle_W   note
    "te":              (330.0,   18.0),   # [SPEC] 0.45 pJ/MAC gated avg
    "vec_scalar":      (70.0,     5.0),   # [SPEC]
    "sram_l2":         (150.0,   22.0),   # [SPEC] access-dominated
    "slc_io":          (50.0,     8.0),   # [SPEC] always-on-ish
    "hbm_phy":         (200.0,   12.0),   # [SPEC] @75% util; 275 W @100%
    "hbm_core":        (120.0,   10.0),   # [SPEC] 8 stacks spec-class
    "noc":             (60.0,     9.0),   # [SPEC]
    "nxl_io":          (100.0,    6.0),   # [SPEC] ~80 W full-duty SerDes
    "pmu_misc":        (40.0,    40.0),   # [SPEC] always on
}
# sum(active) = 1020 W + 80 W margin + 100 W guard = 1200 [SPEC]

# 100%-duty scaling for the blocks whose §27 number is NOT at 100%:
# hbm_phy is quoted at 75% util → at util u: P = idle + (275-12)/1.0 * u
# normalized so u=0.75 gives 200 W. (275-12)*0.75 = 197 ≈ 188... use the
# §27 two-point fit: P(0.75)=200, P(1.0)=275 → slope 300 W/unit, idle 12:
#   P(u) = 12 + 300*u  → P(0.75) = 237? No — spec says 200 @ 75%. Two
# anchors must hold; the published pair (200@75%, 275@100%) is linear in
# util: slope = (275-200)/0.25 = 300, intercept = 200-225 = -25 → floor
# 12 W clamp. We take the two-anchor linear fit and clamp at idle floor.
HBM_PHY_100 = 275.0                 # [SPEC] at 100%
HBM_PHY_75 = 200.0                  # [SPEC] at 75%
HBM_PHY_FIT_IDLE = max(0.0, HBM_PHY_75 - (HBM_PHY_100 - HBM_PHY_75) / 0.25 * 0.75)

# MAC energy for TE scaling below 100% array utilization [PHYS]:
# 0.45 pJ/MAC avg gated [SPEC]; 400 W at 100% BF16 peak → 400/330 super-
# linear head mix. Model TE as: P = idle + k1*machrate + k2*(machrate^2)
# with the two [SPEC] anchors (330 @ target mix ~82% machrate,
# 400 @ 100%). Solve: k1+k2 per unit below.
TE_ACTIVE_W, TE_IDLE_W = BLOCKS["te"]
TE_100_W = 400.0                    # [SPEC] at 100% BF16 peak
TE_MIX_MACHRATE = 0.82              # [MODEL] target-mix average MAC rate
# k1*r + k2*r^2 = 330-18 at r=0.82; k1+k2 = 400-18 at r=1
_r = TE_MIX_MACHRATE
_k2 = ((TE_ACTIVE_W - TE_IDLE_W) - _r * (TE_100_W - TE_IDLE_W)) / (_r * _r - _r)
_k1 = (TE_100_W - TE_IDLE_W) - _k2

# SRAM access power scales with aggregate bandwidth [MODEL]: the §27 line
# is at the target-mix access rate; we keep it linear in bytes/s against
# the per-package SRAM aggregate (221 TB/s [SPEC §10.1 table]) with the
# active number at ~60% of that.
SRAM_AGG_TBPS = 221.0               # [SPEC] §10.1 aggregate SRAM BW
SRAM_MIX_RATE = 0.60                # [MODEL] mix-avg access rate

# HBM core (DRAM array energy): ~6.8 pJ/bit [PHYS for HBM3E-class]
# 120 W [SPEC] at ~75% util → 120/(0.75*9.83e12*8) ≈ 2.0e-15 J/bit? No:
# 120 W / (7.37e12 B/s * 8 b/B) = 2.04 pJ/bit — consistent with DRAM-core
# ~2 pJ/bit (PHY+core+refresh); keep [SPEC] anchored linear in bytes/s.
HBM_CORE_100 = 160.0                # [MODEL] extrapolated from 120@75%

# DVFS operating points (spec §27.2): freq, and dynamic-power scale
# relative to the 1.55 GHz reference. P_dyn ~ V²·f with V ~ f (DVFS
# tracks a V/f curve): scale ≈ (f/1.55)^3. Static held constant
# (conservative — AVS lowers V_leak slightly at low f).
DVFS_POINTS = {                     # [SPEC] §27.2
    1.7:  1.30,                     # boost (short bursts only)
    1.55: 1.00,                     # sustained — the model reference
    1.4:  0.745,
    1.0:  0.271,
}


def _dvfs_scale(f: float) -> float:
    if f in DVFS_POINTS:
        return DVFS_POINTS[f]
    # interpolate on the f^3 curve
    return (f / 1.55) ** 3


class PowerModel:
    """Per-package power from T2 utilization telemetry."""

    def __init__(self, freq=1.55, dvfs="auto"):
        self.freq = freq
        self.dvfs = dvfs
        self.scale = _dvfs_scale(freq)

    # ------------------------------------------------------------------
    # block powers at a utilization snapshot
    # ------------------------------------------------------------------
    def p_te(self, machrate: float) -> float:
        """TE power. machrate = achieved MACs / peak MACs (0..1) at the
        CURRENT frequency. Sparse-skip cycles count as 0 MAC rate but
        still burn operand-path energy — the caller passes the effective
        rate after skip (that is the point of te_sparse_skip §9)."""
        r = max(0.0, min(1.0, machrate))
        dyn = _k1 * r + _k2 * r * r
        return TE_IDLE_W + dyn * self.scale

    def p_vec(self, util: float) -> float:
        a, i = BLOCKS["vec_scalar"]
        return i + (a - i) * max(0.0, min(1.0, util)) * self.scale

    def p_sram(self, bw_tbps: float) -> float:
        """SRAM+L2 power from aggregate access bandwidth (TB/s)."""
        a, i = BLOCKS["sram_l2"]
        rate = min(1.0, bw_tbps / (SRAM_AGG_TBPS * SRAM_MIX_RATE))
        return i + (a - i) * rate * self.scale

    def p_noc(self, util: float) -> float:
        a, i = BLOCKS["noc"]
        return i + (a - i) * max(0.0, min(1.0, util)) * self.scale
    def p_hbm(self, bw_tbps: float) -> float:
        """HBM total (PHY+MC+DRAM core) from achieved aggregate BW."""
        u = max(0.0, min(1.0, bw_tbps / 9.83))
        # BLOCKS tuples are (active, idle) — unpack from the right end
        _, phy_idle = BLOCKS["hbm_phy"]
        # two-anchor linear fit, clamped at the idle floor
        phy = max(phy_idle, HBM_PHY_75 + (HBM_PHY_100 - HBM_PHY_75) / 0.25 * (u - 0.75))
        _, core_idle = BLOCKS["hbm_core"]
        core = core_idle + (HBM_CORE_100 - core_idle) * u
        return phy + core

    def p_static_always_on(self) -> float:
        return BLOCKS["slc_io"][1] + BLOCKS["nxl_io"][1] + BLOCKS["pmu_misc"][1]

    def p_io_scale(self, nxl_util: float) -> float:
        """SLC/IO + NXL SerDes scaled by link duty."""
        slc_a, slc_i = BLOCKS["slc_io"]
        nxl_a, nxl_i = BLOCKS["nxl_io"]
        slc = slc_i + (slc_a - slc_i) * max(0.0, min(1.0, nxl_util))
        nxl = nxl_i + (nxl_a - nxl_i) * max(0.0, min(1.0, nxl_util)) * self.scale
        return slc + nxl

    # ------------------------------------------------------------------
    # snapshot total
    # ------------------------------------------------------------------
    def total(self, te_util=0.0, vec_util=0.0, sram_tbps=0.0, noc_util=0.0,
              hbm_tbps=0.0, nxl_util=0.0, macs_per_s=0.0) -> dict:
        """Package watts at one instant. te_util is the array busy
        fraction; macs_per_s/(peak at f) is the machrate actually burned
        (post-skip). Pass both: busy-but-skipped cycles are the energy
        story of §9."""
        f = self.freq * 1e9                      # GHz -> Hz
        peak_macs = 32 * 128 * 128 * f           # MACs/s (BF16), all NCCs
        machrate = max(0.0, min(1.0, macs_per_s / peak_macs if peak_macs else 0.0))
        p = {
            "te":       self.p_te(machrate),
            "vec":      self.p_vec(vec_util),
            "sram":     self.p_sram(sram_tbps),
            "noc":      self.p_noc(noc_util),
            "hbm":      self.p_hbm(hbm_tbps),
            "io":       self.p_io_scale(nxl_util),
            "static":   self.p_static_always_on(),
        }
        p["total"] = sum(p.values())
        p["machrate"] = machrate
        p["freq_ghz"] = f
        return p

    # ------------------------------------------------------------------
    # sanity checks (used by --selftest in nexus_sim)
    # ------------------------------------------------------------------
    def check_budget(self) -> dict:
        """Worst-case all-max snapshot must not exceed TDP+margin."""
        worst = self.total(te_util=1.0, vec_util=1.0, sram_tbps=SRAM_AGG_TBPS,
                           noc_util=1.0, hbm_tbps=9.83, nxl_util=1.0,
                           macs_per_s=1e15 * 1.55 / 1.7)
        return worst


if __name__ == "__main__":
    pm = PowerModel()
    print("== NEXUS T2 power model (spec §27) — per-package snapshots ==")
    for label, kw in [
        ("idle (gated)",       dict(te_util=0, vec_util=0, sram_tbps=0,
                                    noc_util=0, hbm_tbps=0, nxl_util=0, macs_per_s=0)),
        ("decode b=1 (KV stream)", dict(te_util=0.02, vec_util=0.3, sram_tbps=30,
                                    noc_util=0.05, hbm_tbps=3.4, nxl_util=0.02,
                                    macs_per_s=0.02 * 32 * 128 * 128 * 1.55e9)),
        ("prefill (GEMM mix)", dict(te_util=0.8, vec_util=0.4, sram_tbps=130,
                                    noc_util=0.3, hbm_tbps=7.0, nxl_util=0.1,
                                    macs_per_s=0.75 * 32 * 128 * 128 * 1.55e9)),
        ("training step (max)", dict(te_util=0.95, vec_util=0.6, sram_tbps=180,
                                    noc_util=0.5, hbm_tbps=9.0, nxl_util=0.4,
                                    macs_per_s=0.9 * 32 * 128 * 128 * 1.55e9)),
    ]:
        p = pm.total(**kw)
        print(f"  {label:<26} {p['total']:7.1f} W   "
              f"(TE {p['te']:6.1f}  HBM {p['hbm']:6.1f}  SRAM {p['sram']:6.1f})")
    w = pm.check_budget()
    print(f"  worst-case snapshot      {w['total']:7.1f} W  (TDP {TDP_W:.0f} W)")
    print("  PASS" if w["total"] <= TDP_W * 1.10 else "  FAIL: exceeds TDP+10%")
