"""Opt-in biological credit-assignment helpers for Phase 6 SHD v2 (CPU float64).

Implements two neuroscience-grounded credit-assignment mechanisms approved for testing
against the Phase 6 SHD v2 e-prop anchor (see docs/research/BIOLOGICAL_CREDIT_ASSIGNMENT_20270101.md
and docs/validation/V0_8_0_PHASE6_SHD_V2_CREDIT_ASSIGNMENT_PREREG_20270101.md):

  1. Test D1 — Segregated dendritic feedback compartment (Urbanczik & Senn 2014,
     Neuron 81:521-528; Guerguiev et al. 2017, eLife 6:e22901; Sacramento et al. 2018,
     NeurIPS 31 arXiv:1810.11393; Francioni et al. 2026, Nature 652:1254-1263):
     Repurposes the last existing dendrite branch (dend_{K-1}) of UnifiedNeuronV1 as an
     electrotonically attenuated apical-like feedback compartment (no new neuron category).
  2. Test B1 — Burst-dependent plasticity & BAC multiplexing (Payeur et al. 2021,
     Nat. Neurosci. 24:1010-1019; Naud & Sprekeler 2018, PNAS 115:E6329-E6338;
     Larkum et al. 1999, Nature 398:338-341):
     Single spikes (events) carry forward signals while short high-frequency bursts
     (ISI <= 16 ms) gate local synaptic plasticity via (b_i - p_bar_i * e_i) * elig_ij.

Strictly opt-in: zero dopamine/NE/attention/importance scalars; implicit Backward Euler
Schur-complement solver and loud OOB/non-finite guard preserved; CPU float64 enforced.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple

import torch

from ..config import NeuronConfig, SolverConfig
from ..neuron.unified_neuron import UnifiedNeuronV1

AnchorProfile = Literal["benchmark_best", "ref_a", "ref_b", "ref_ab"]

# Refinement overrides matching scripts/run_v080_phase6_shd_v2_refinement_worker.py
ANCHOR_PROFILE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "benchmark_best": {},
    "ref_a": dict(stp_enabled=True, stp_u_baseline=0.50, stp_tau_d_ms=450.0, stp_tau_f_ms=20.0),
    "ref_b": dict(
        soft_weight_bounds=True,
        homeostatic_scaling_enabled=True,
        homeostatic_target_spikes_per_neuron=1.0,
        homeostatic_rate=0.01,
    ),
    "ref_ab": dict(
        stp_enabled=True,
        stp_u_baseline=0.50,
        stp_tau_d_ms=450.0,
        stp_tau_f_ms=20.0,
        soft_weight_bounds=True,
        homeostatic_scaling_enabled=True,
        homeostatic_target_spikes_per_neuron=1.0,
        homeostatic_rate=0.01,
    ),
}

# Biologically derived parameter sets with explicit citations (see preregistration doc)
D1_PARAMS: Dict[str, Any] = dict(
    dendritic_error_enabled=True,
    feedback_target="apical",
    feedback_shuffle=False,
    apical_axial_scale=0.20,     # Larkum 1999; Guerguiev 2017; Sacramento 2018 (~10-25% apical/basal coupling)
    fb_delay_ms=5.0,             # Schmolesky 1998; Bullier 2001 (~5-15 ms cortical feedback latency)
    tau_fb_ms=20.0,              # Larkum 1999; Doron 2020 (~15-30 ms L1 feedback AMPA/NMDA EPSP decay)
    fb_gain_nS=4.0,              # Francioni 2026 (physiological ~5-20 mV apical deflections without OOB)
    dend_error_v_scale_mV=10.0,  # Urbanczik & Senn 2014 (~5-15 mV dendritic plasticity voltage scale)
)

BURST_PARAMS: Dict[str, Any] = dict(
    burst_plasticity_enabled=True,
    fb_delay_ms=5.0,             # Schmolesky 1998; Bullier 2001
    burst_isi_ms=16.0,           # Larkum 1999; Naud & Sprekeler 2018; Payeur 2021 (10-20 ms intra-burst ISI)
    tau_bac_ms=10.0,             # Larkum et al. 1999 (5-15 ms BAC coincidence window)
    bac_gain_nS=18.0,            # Conductance-based post-event somatic burst recruitment (E_rev = 0 mV)
    burst_p_init=0.20,           # Naud & Sprekeler 2018 (~10-30% sparse cortical burst fraction)
    burst_baseline_alpha=0.05,   # Slow neuron-local EMA for baseline burst probability p_bar_i
)


class StarDendriteFeedbackNeuron(UnifiedNeuronV1):
    """UnifiedNeuronV1 with per-branch axial conductance for a repurposed feedback dendrite.

    Not a new neuron category: uses the exact same star topology (dend_0..dend_{K-1} <-> soma <-> AIS),
    implicit Backward Euler Schur-complement solver, and AIS spike initiation, differing only in
    assigning g_ds_apical = apical_axial_scale * g_axial_dend_soma_nS to dend_{K-1}.
    Reduces identically to UnifiedNeuronV1 when apical_axial_scale == 1.0.
    """

    def __init__(
        self,
        config: NeuronConfig,
        solver: SolverConfig,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        apical_axial_scale: float = 0.20,
    ) -> None:
        if config.point_neuron or config.num_dendrites < 2:
            raise ValueError("StarDendriteFeedbackNeuron requires num_dendrites >= 2")
        if apical_axial_scale <= 0.0:
            raise ValueError(f"apical_axial_scale must be > 0, got {apical_axial_scale}")
        super().__init__(config=config, solver=solver, batch_size=batch_size, device=device)
        self.apical_axial_scale = float(apical_axial_scale)
        K = self.cfg.num_dendrites
        g_ds = float(self.cfg.g_axial_dend_soma_nS)
        g_vec = [g_ds] * K
        g_vec[K - 1] = g_ds * self.apical_axial_scale
        self.g_ds_vec = torch.tensor(g_vec, dtype=self.dtype, device=self.device)  # [K]
        self.g_ds_sum = float(self.g_ds_vec.sum().item())
        # Keep G_ax consistent with the heterogeneous axial conductances for diagnostics
        s = self.soma_idx
        self.G_ax.zero_()
        for k in range(K):
            gk = float(g_vec[k])
            self.G_ax[k, s] = gk
            self.G_ax[s, k] = gk
            self.G_ax[k, k] = -gk
            self.G_ax[s, s] -= gk
        g_sa = float(self.cfg.g_axial_soma_ais_nS)
        a = self.spike_idx
        self.G_ax[s, a] = g_sa
        self.G_ax[a, s] = g_sa
        self.G_ax[s, s] -= g_sa
        self.G_ax[a, a] = -g_sa

    def _solve_star_schur(
        self,
        diag_vals: torch.Tensor,
        rhs: torch.Tensor,
        ais_clamped: torch.Tensor,
        ais_clamp_v: float,
    ) -> torch.Tensor:
        """Exact O(K) analytical Schur-complement solve with per-dendrite axial conductance."""
        K = self.cfg.num_dendrites
        s = self.soma_idx
        a = self.spike_idx
        g_vec = self.g_ds_vec.unsqueeze(0)  # [1, K]
        g_sa = self.cfg.g_axial_soma_ais_nS

        d_d = diag_vals[:, :K] + g_vec
        d_s = diag_vals[:, s] + (self.g_ds_sum + g_sa)
        d_a = diag_vals[:, a] + g_sa

        alpha_a_free = rhs[:, a] / d_a
        beta_a_free = g_sa / d_a
        alpha_a = torch.where(ais_clamped, torch.full_like(alpha_a_free, ais_clamp_v), alpha_a_free)
        beta_a = torch.where(ais_clamped, torch.zeros_like(beta_a_free), beta_a_free)

        inv_d_d = 1.0 / d_d
        schur_s = d_s - ((g_vec * g_vec) * inv_d_d).sum(dim=1) - g_sa * beta_a
        rhs_s = rhs[:, s] + (g_vec * rhs[:, :K] * inv_d_d).sum(dim=1) + g_sa * alpha_a
        v_s = rhs_s / schur_s

        v_d = (rhs[:, :K] + g_vec * v_s.unsqueeze(-1)) * inv_d_d
        v_a = alpha_a + beta_a * v_s
        return torch.cat([v_d, v_s.unsqueeze(-1), v_a.unsqueeze(-1)], dim=1)


def credit_assignment_arm_specs() -> List[Tuple[str, Dict[str, Any]]]:
    """Return the 8 preregistered credit-assignment arms as (name, overrides_over_anchor)."""
    return [
        ("Anchor_Eprop_Symmetric", {}),
        ("Control_Frozen", dict(credit_mode="frozen", eta_syn=0.0)),
        ("Control_Eprop_RandomFA", dict(credit_mode="eprop_random_fa")),
        ("Control_D1_ShuffledFeedback", {**D1_PARAMS, 'feedback_shuffle': True}),
        ("Control_SomaDelivered", dict(**{**D1_PARAMS, "feedback_target": "soma"})),
        ("D1_DendriticError", dict(**D1_PARAMS)),
        ("Burst_Payeur", dict(**BURST_PARAMS)),
        ("D1_Burst_Combined", dict(**{**D1_PARAMS, **BURST_PARAMS})),
    ]


def build_credit_assignment_arms(anchor_profile: AnchorProfile = "benchmark_best") -> List[Any]:
    """Build all 8 Phase 6 SHD v2 credit-assignment arm configs from the shared benchmark best arm."""
    from .phase6_shd_v2 import make_shd_v2_benchmark_best_arm_config

    if anchor_profile not in ANCHOR_PROFILE_OVERRIDES:
        raise ValueError(f"Unknown anchor_profile={anchor_profile!r}; expected one of {sorted(ANCHOR_PROFILE_OVERRIDES)}")
    base_ov = dict(ANCHOR_PROFILE_OVERRIDES[anchor_profile])
    arms = []
    for name, arm_ov in credit_assignment_arm_specs():
        kw = dict(base_ov)
        kw.update(arm_ov)
        arms.append(make_shd_v2_benchmark_best_arm_config(name=name, **kw))
    return arms
