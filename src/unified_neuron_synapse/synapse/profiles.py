"""Opt-in Phase 5C.7 per-cell-type synapse profiles.

All profiles are strictly opt-in (default="default" preserves Phase 5 bit-identically).
Provenance distinguishes direct human L2/3 experimental targets from engineering assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SynapseProfile:
    name: str
    g_bar_ampa_nS: float
    tau_rise_ampa_ms: float
    tau_decay_ampa_ms: float
    g_bar_nmda_nS: float
    tau_rise_nmda_ms: float
    tau_decay_nmda_ms: float
    u_baseline: float
    tau_f_ms: float
    tau_d_ms: float
    delay_ms: float
    facilitation_enabled: bool = True
    provenance: str = ""


SYNAPSE_PROFILES: Dict[str, SynapseProfile] = {
    "default": SynapseProfile(
        name="default",
        g_bar_ampa_nS=55.0,
        tau_rise_ampa_ms=0.0,
        tau_decay_ampa_ms=6.0,
        g_bar_nmda_nS=0.0,
        tau_rise_nmda_ms=2.0,
        tau_decay_nmda_ms=60.0,
        u_baseline=0.35,
        tau_f_ms=100.0,
        tau_d_ms=150.0,
        delay_ms=1.0,
        facilitation_enabled=True,
        provenance="Phase 5 default AMPA-only synapse (engineering baseline).",
    ),
    "human_l23_hunt_slowap_like": SynapseProfile(
        name="human_l23_hunt_slowap_like",
        g_bar_ampa_nS=1.35,
        tau_rise_ampa_ms=0.5,
        tau_decay_ampa_ms=6.0,
        g_bar_nmda_nS=4.35,
        tau_rise_nmda_ms=2.0,
        tau_decay_nmda_ms=60.0,
        u_baseline=0.25,
        tau_f_ms=50.0,
        tau_d_ms=65.0,
        delay_ms=1.0,
        facilitation_enabled=True,
        provenance=(
            "Direct human L2/3 target (Hunt et al. 2022 median EPSP ~1.12 mV, ~1.5 ms latency, "
            "~23% NMDA; Planert 2025/2026 SlowAP depressing PPR ~0.87-0.95); conductance scaled "
            "to model R_in (engineering assumption)."
        ),
    ),
    "human_l23_planert_fastap_like": SynapseProfile(
        name="human_l23_planert_fastap_like",
        g_bar_ampa_nS=2.6,
        tau_rise_ampa_ms=0.5,
        tau_decay_ampa_ms=5.0,
        g_bar_nmda_nS=3.5,
        tau_rise_nmda_ms=2.0,
        tau_decay_nmda_ms=60.0,
        u_baseline=0.14,
        tau_f_ms=160.0,
        tau_d_ms=50.0,
        delay_ms=1.1,
        facilitation_enabled=True,
        provenance=(
            "Direct human L2/3 target (Planert et al. 2025/2026 FastAP/LowRin facilitating "
            "PPR ~1.15-1.33, EPSP 0.31-1.14 mV); conductance scaled to model R_in (engineering assumption)."
        ),
    ),
}


def get_synapse_profile(name: str) -> SynapseProfile:
    if name not in SYNAPSE_PROFILES:
        raise ValueError(f"Unknown synapse_profile {name!r}; expected one of {sorted(SYNAPSE_PROFILES)}")
    return SYNAPSE_PROFILES[name]
