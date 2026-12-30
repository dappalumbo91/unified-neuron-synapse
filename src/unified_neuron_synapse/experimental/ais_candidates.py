"""Phase 5C.6 WP1: Isolated AIS Initiation Candidate Models (Development Only).

Compares three AIS models coupled to the IDENTICAL dendritic and somatic compartments:
  (a) adex_control: Unchanged UnifiedNeuronV1 AdEx AIS (exact default control).
  (b) minimal_na_ais: Single-compartment conductance-based AIS with minimal Na+/K+ states
      (m_na, h_na, n_k; 3 added channel states, no hard voltage reset).
  (c) two_region_ais: Proximal (NaV1.2-like, 9-14 um, Tian et al. 2014) + Distal
      (NaV1.6-like, 25-29 um, Tian et al. 2014; Kv1-like, Mittermaier et al. 2024)
      coupled via explicit axial conductances (soma <-> prox_AIS <-> dist_AIS).

Every parameter carries an explicit provenance tag in PARAMETER_PROVENANCE:
  - "direct_human"
  - "animal (<species>)"
  - "engineering_assumption"

NOT tuned to P3-H. NEVER imported by default engine code.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..compartments.nonlinearities import (
    dcaap_has_kinetics,
    dcaap_kinetic_step,
    dendritic_active_current,
    nmda_mg_block,
)
from ..config import NeuronConfig, SolverConfig
from ..neuron.unified_neuron import UnifiedNeuronV1


PARAMETER_PROVENANCE: Dict[str, Dict[str, str]] = {
    "proximal_ais_location_um": {
        "value": "9-14 um from soma (effective proximal compartment)",
        "provenance": "direct_human",
        "source": "Tian et al. 2014 (PMID 25294986), human cortical pyramidal AIS NaV1.2 peak",
    },
    "distal_ais_location_um": {
        "value": "25-29 um from soma (effective distal compartment)",
        "provenance": "direct_human",
        "source": "Tian et al. 2014 (PMID 25294986), human cortical pyramidal AIS NaV1.6 peak",
    },
    "kv1_distal_ais_presence": {
        "value": "Distal AIS Kv1-like fast activating/slow inactivating K+ current",
        "provenance": "direct_human",
        "source": "Mittermaier et al. 2024, human axonal Kv1 channels regulating AP repolarization/width",
    },
    "soma_to_axon_latency_ms": {
        "value": "0.33 ms (velocity 0.85 m/s)",
        "provenance": "direct_human",
        "source": "Olah et al. 2025, human L2/3 pyramidal axonal propagation",
    },
    "dendritic_load_morphology": {
        "value": "4-branch reduced dendrite load (17.5 pF/branch, g_ax=6.0 nS)",
        "provenance": "engineering_assumption",
        "source": "Reduced compartmental approximation; human total dendritic length ~14,533 um (Mohan et al. 2015, direct_human)",
    },
    "e_na_mV": {
        "value": "+55.0 mV",
        "provenance": "animal (mammalian cortical standard)",
        "source": "Standard mammalian cortical pyramidal Na+ reversal potential",
    },
    "e_k_mV": {
        "value": "-85.0 mV",
        "provenance": "animal (mammalian cortical standard)",
        "source": "Standard mammalian cortical pyramidal K+ reversal potential",
    },
    "nav12_vs_nav16_v_half_shift_mV": {
        "value": "NaV1.6 V_1/2 = -43 mV vs NaV1.2 V_1/2 = -31 mV (12 mV hyperpolarized shift)",
        "provenance": "animal (rodent cortical)",
        "source": "Hu et al. 2009 (rodent L5 pyramidal AIS NaV1.6 vs NaV1.2 activation shift); spatial segregation confirmed in human by Tian et al. 2014",
    },
    "minimal_na_g_bar_nS": {
        "value": "g_Na = 900 nS, g_K = 280 nS (C_ais = 18 pF)",
        "provenance": "engineering_assumption",
        "source": "Biophysically scaled to C_ais = 18 pF (50 nS/pF Na+, ~15.5 nS/pF K+) without tuning to P3-H",
    },
    "two_region_g_bar_nS": {
        "value": "Proximal: C_p=9 pF, g_Na12=450 nS, g_Kp=140 nS; Distal: C_d=9 pF, g_Na16=650 nS, g_Kv1=220 nS; g_ax_sp=40 nS, g_ax_pd=50 nS",
        "provenance": "engineering_assumption",
        "source": "Splits C_ais=18 pF into proximal/distal halves with distal NaV1.6 enrichment (Tian et al. 2014) and distal Kv1 (Mittermaier et al. 2024)",
    },
    "spike_detect_dvdt_threshold": {
        "value": "dV/dt >= 10 mV/ms (waveform threshold definition); upward crossing V >= -10 mV (discrete event emission)",
        "provenance": "direct_human",
        "source": "Matches DANDI:002018 sample waveform audit definition (dV/dt >= 10 mV/ms)",
    },
}


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _gate_step(g: np.ndarray, g_inf: np.ndarray, tau_ms: np.ndarray | float, dt: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-dt / np.maximum(1e-4, tau_ms))
    return g + (g_inf - g) * alpha


def _nav_kinetics(
    v: np.ndarray, v_half_m: float, k_m: float, v_half_h: float, k_h: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smooth cortical NaV activation/inactivation kinetics (m_inf, tau_m, h_inf, tau_h)."""
    m_inf = _sigmoid((v - v_half_m) / k_m)
    tau_m = 0.05 + 0.20 / np.cosh(np.clip((v - v_half_m) / 15.0, -20.0, 20.0))
    h_inf = _sigmoid(-(v - v_half_h) / k_h)
    tau_h = 0.35 + 4.5 / np.cosh(np.clip((v - v_half_h) / 12.0, -20.0, 20.0))
    return m_inf, tau_m, h_inf, tau_h


def _kv_kinetics(v: np.ndarray, v_half_n: float = -32.0, k_n: float = 9.0) -> Tuple[np.ndarray, np.ndarray]:
    """Delayed-rectifier K+ kinetics (n_inf, tau_n)."""
    n_inf = _sigmoid((v - v_half_n) / k_n)
    tau_n = 0.40 + 3.5 / np.cosh(np.clip((v - v_half_n) / 18.0, -20.0, 20.0))
    return n_inf, tau_n


def _kv1_kinetics(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast-activating, slow-inactivating axonal Kv1-like kinetics (Mittermaier et al. 2024)."""
    n_inf = _sigmoid((v - (-42.0)) / 7.5)
    tau_n = 0.30 + 1.8 / np.cosh(np.clip((v - (-42.0)) / 14.0, -20.0, 20.0))
    h_inf = _sigmoid(-(v - (-58.0)) / 8.0)
    tau_h = 25.0 + 40.0 / np.cosh(np.clip((v - (-58.0)) / 12.0, -20.0, 20.0))
    return n_inf, tau_n, h_inf, tau_h


@dataclasses.dataclass
class AISStepOutput:
    v_dend_mV: np.ndarray     # [B, K]
    v_soma_mV: np.ndarray     # [B]
    v_ais_mV: np.ndarray      # [B] (distal AIS for two_region_ais)
    v_ais_prox_mV: Optional[np.ndarray]  # [B] for two_region_ais, else None
    spikes: np.ndarray        # [B] bool


class ExperimentalAISNeuron:
    """Unified isolated harness for comparing (a) adex_control, (b) minimal_na_ais, (c) two_region_ais."""

    def __init__(
        self,
        model_type: str,
        base_cfg: NeuronConfig,
        dt_ms: float = 0.25,
        substeps: int = 10,
        batch_size: int = 1,
    ) -> None:
        assert model_type in ("adex_control", "minimal_na_ais", "two_region_ais"), f"Unknown model_type: {model_type}"
        self.model_type = model_type
        self.cfg = base_cfg
        self.dt_ms = float(dt_ms)
        self.substeps = max(1, int(substeps))
        self.B = int(batch_size)
        self.K = int(base_cfg.num_dendrites)
        self.e_na = 55.0
        self.e_k = -85.0

        # Parameter and dynamic state counts (for WP4 reporting)
        if model_type == "adex_control":
            self.n_ais_params = 8
            self.n_ais_states = 3  # v_ais, w_a, ref
            self._ctrl = UnifiedNeuronV1(base_cfg, SolverConfig(dt_ms=dt_ms, adex_substeps=4), batch_size=batch_size)
        elif model_type == "minimal_na_ais":
            self.n_ais_params = 12
            self.n_ais_states = 6  # v_ais, m_na, h_na, n_k, w_a, in_spike
            self._ctrl = None
        else:
            self.n_ais_params = 20
            self.n_ais_states = 11  # v_p, v_d, m12, h12, np, m16, h16, nkv1, hkv1, w_a, in_spike
            self._ctrl = None

        self.reset_state()

    def reset_state(self) -> None:
        el = float(self.cfg.e_leak_mV)
        if self.model_type == "adex_control":
            assert self._ctrl is not None
            self._ctrl.reset_state()
            return

        self.v_dend = np.full((self.B, self.K), el, dtype=np.float64)
        self.v_soma = np.full((self.B,), el, dtype=np.float64)
        self.w_a = np.zeros((self.B,), dtype=np.float64)
        self.in_spike = np.zeros((self.B,), dtype=bool)
        self.dcaap_m = torch.zeros((self.B, self.K), dtype=torch.float64)
        self.dcaap_h = torch.ones((self.B, self.K), dtype=torch.float64)
        self.dcaap_r = torch.zeros((self.B, self.K), dtype=torch.float64)
        self.dcaap_ref = torch.zeros((self.B, self.K), dtype=torch.float64)

        if self.model_type == "minimal_na_ais":
            self.v_ais = np.full((self.B,), el, dtype=np.float64)
            m0, _, h0, _ = _nav_kinetics(self.v_ais, -38.0, 6.0, -60.0, 6.5)
            n0, _ = _kv_kinetics(self.v_ais, -32.0, 9.0)
            self.m_na = m0.copy()
            self.h_na = h0.copy()
            self.n_k = n0.copy()
        else:
            self.v_ais_prox = np.full((self.B,), el, dtype=np.float64)
            self.v_ais = np.full((self.B,), el, dtype=np.float64)
            m12, _, h12, _ = _nav_kinetics(self.v_ais_prox, -31.0, 6.0, -55.0, 6.5)
            np0, _ = _kv_kinetics(self.v_ais_prox, -30.0, 9.0)
            m16, _, h16, _ = _nav_kinetics(self.v_ais, -43.0, 5.5, -62.0, 6.5)
            nk1, _, hk1, _ = _kv1_kinetics(self.v_ais)
            self.m_12, self.h_12, self.n_p = m12.copy(), h12.copy(), np0.copy()
            self.m_16, self.h_16 = m16.copy(), h16.copy()
            self.n_kv1, self.h_kv1 = nk1.copy(), hk1.copy()

    def step(
        self,
        g_ampa_dend_nS: Optional[np.ndarray] = None,
        g_nmda_dend_nS: Optional[np.ndarray] = None,
        i_soma_pA: Optional[np.ndarray] = None,
    ) -> AISStepOutput:
        """Advance one dt_ms step with identical dendritic/somatic inputs across all 3 models."""
        B, K = self.B, self.K
        ga_d = np.zeros((B, K), dtype=np.float64) if g_ampa_dend_nS is None else np.asarray(g_ampa_dend_nS, dtype=np.float64)
        gn_d = np.zeros((B, K), dtype=np.float64) if g_nmda_dend_nS is None else np.asarray(g_nmda_dend_nS, dtype=np.float64)
        i_s = np.zeros((B,), dtype=np.float64) if i_soma_pA is None else np.asarray(i_soma_pA, dtype=np.float64)

        if self.model_type == "adex_control":
            assert self._ctrl is not None
            n_comp = K + 2
            ga_t = torch.zeros((B, n_comp), dtype=torch.float64)
            gn_t = torch.zeros((B, n_comp), dtype=torch.float64)
            gg_t = torch.zeros((B, n_comp), dtype=torch.float64)
            ie_t = torch.zeros((B, n_comp), dtype=torch.float64)
            ga_t[:, :K] = torch.from_numpy(ga_d)
            gn_t[:, :K] = torch.from_numpy(gn_d)
            ie_t[:, K] = torch.from_numpy(i_s)
            out = self._ctrl.step(g_ampa_nS=ga_t, g_nmda_nS=gn_t, g_gaba_a_nS=gg_t, i_ext_pA=ie_t)
            v_np = out.v_mV.detach().cpu().numpy()
            return AISStepOutput(
                v_dend_mV=v_np[:, :K].copy(),
                v_soma_mV=v_np[:, K].copy(),
                v_ais_mV=v_np[:, K + 1].copy(),
                v_ais_prox_mV=None,
                spikes=out.spikes.detach().cpu().numpy().astype(bool),
            )

        # Active dendritic current (once per outer dt, matching UnifiedNeuronV1)
        i_dcaap = np.zeros((B, K), dtype=np.float64)
        if self.cfg.dendritic_mode != "linear":
            vd_t = torch.from_numpy(self.v_dend)
            if dcaap_has_kinetics(self.cfg):
                ia, self.dcaap_m, self.dcaap_h, self.dcaap_r, self.dcaap_ref = dcaap_kinetic_step(
                    vd_t, self.dcaap_m, self.dcaap_h, self.dcaap_r, self.dcaap_ref, self.cfg, self.dt_ms
                )
            else:
                ia = dendritic_active_current(vd_t, self.cfg)
            i_dcaap = (-ia).detach().cpu().numpy()  # positive = inward depolarizing current

        el = float(self.cfg.e_leak_mV)
        cd = float(self.cfg.c_dend_pF)
        gld = float(self.cfg.g_leak_dend_nS)
        gds = float(self.cfg.g_axial_dend_soma_nS)
        cs = float(self.cfg.c_soma_pF)
        gls = float(self.cfg.g_leak_soma_nS)
        gsa = float(self.cfg.g_axial_soma_ais_nS)
        cais = float(self.cfg.c_ais_pF)
        glais = float(self.cfg.g_leak_ais_nS)
        e_ampa = float(self.cfg.e_ampa_mV)
        e_nmda = float(self.cfg.e_nmda_mV)
        mg_mM = float(self.cfg.mg_mM)
        a_w = float(self.cfg.a_ais_nS)
        b_w = float(self.cfg.b_ais_pA)
        tau_w = float(self.cfg.tau_w_ais_ms)

        dt_sub = self.dt_ms / self.substeps
        spiked_any = np.zeros((B,), dtype=bool)

        for _ in range(self.substeps):
            # NMDA Mg block at current dendritic voltage
            if np.any(gn_d > 0.0):
                b_mg = 1.0 / (1.0 + (mg_mM / 3.57) * np.exp(-0.062 * np.clip(self.v_dend, -120.0, 60.0)))
                gn_eff = gn_d * b_mg
            else:
                gn_eff = 0.0

            # Dendrite implicit step coupled to soma
            g_syn_d = ga_d + gn_eff
            i_syn_e_d = ga_d * e_ampa + gn_eff * e_nmda
            # Backward Euler for dendrites given current v_soma
            denom_d = (cd / dt_sub) + gld + gds + g_syn_d
            rhs_d = (cd / dt_sub) * self.v_dend + gld * el + gds * self.v_soma[:, None] + i_syn_e_d + i_dcaap
            v_dend_new = rhs_d / denom_d

            if self.model_type == "minimal_na_ais":
                # Update channel gates via exponential Euler
                m_inf, tau_m, h_inf, tau_h = _nav_kinetics(self.v_ais, -38.0, 6.0, -60.0, 6.5)
                n_inf, tau_n = _kv_kinetics(self.v_ais, -32.0, 9.0)
                self.m_na = _gate_step(self.m_na, m_inf, tau_m, dt_sub)
                self.h_na = _gate_step(self.h_na, h_inf, tau_h, dt_sub)
                self.n_k = _gate_step(self.n_k, n_inf, tau_n, dt_sub)

                g_na = 900.0 * (self.m_na ** 3) * self.h_na
                g_k = 280.0 * (self.n_k ** 4)

                # Coupled 2x2 implicit solve for (v_soma, v_ais)
                a11 = (cs / dt_sub) + gls + K * gds + gsa
                a12 = -gsa
                b1 = (cs / dt_sub) * self.v_soma + gls * el + gds * v_dend_new.sum(axis=1) + i_s

                a21 = -gsa
                a22 = (cais / dt_sub) + glais + gsa + g_na + g_k
                b2 = (cais / dt_sub) * self.v_ais + glais * el + g_na * self.e_na + g_k * self.e_k - self.w_a

                det = a11 * a22 - a12 * a21
                v_soma_new = (a22 * b1 - a12 * b2) / det
                v_ais_new = (-a21 * b1 + a11 * b2) / det

                # Hysteresis spike event detection (upward crossing >= -10 mV, re-arm below -35 mV)
                new_spk = (~self.in_spike) & (v_ais_new >= -10.0)
                self.in_spike = np.where(new_spk, True, np.where(v_ais_new <= -35.0, False, self.in_spike))
                spiked_any |= new_spk

                # Adaptation update (same a, b, tau_w as AdEx control)
                self.w_a = self.w_a + (dt_sub / max(1e-6, tau_w)) * (a_w * (v_ais_new - el) - self.w_a)
                self.w_a = np.where(new_spk, self.w_a + b_w, self.w_a)

                self.v_dend = v_dend_new
                self.v_soma = v_soma_new
                self.v_ais = v_ais_new
            else:
                # Two-region AIS: soma <-> prox_AIS (NaV1.2) <-> dist_AIS (NaV1.6 + Kv1)
                m12_i, tm12, h12_i, th12 = _nav_kinetics(self.v_ais_prox, -31.0, 6.0, -55.0, 6.5)
                np_i, tnp = _kv_kinetics(self.v_ais_prox, -30.0, 9.0)
                m16_i, tm16, h16_i, th16 = _nav_kinetics(self.v_ais, -43.0, 5.5, -62.0, 6.5)
                nk1_i, tnk1, hk1_i, thk1 = _kv1_kinetics(self.v_ais)

                self.m_12 = _gate_step(self.m_12, m12_i, tm12, dt_sub)
                self.h_12 = _gate_step(self.h_12, h12_i, th12, dt_sub)
                self.n_p = _gate_step(self.n_p, np_i, tnp, dt_sub)
                self.m_16 = _gate_step(self.m_16, m16_i, tm16, dt_sub)
                self.h_16 = _gate_step(self.h_16, h16_i, th16, dt_sub)
                self.n_kv1 = _gate_step(self.n_kv1, nk1_i, tnk1, dt_sub)
                self.h_kv1 = _gate_step(self.h_kv1, hk1_i, thk1, dt_sub)

                cp, cd_ais = 0.5 * cais, 0.5 * cais
                glp, gld_ais = 0.5 * glais, 0.5 * glais
                g_sp = gsa        # 40 nS soma <-> proximal AIS
                g_pd = 50.0       # 50 nS proximal <-> distal AIS

                g_na12 = 450.0 * (self.m_12 ** 3) * self.h_12
                g_kp = 140.0 * (self.n_p ** 4)
                g_na16 = 650.0 * (self.m_16 ** 3) * self.h_16
                g_kv1 = 220.0 * (self.n_kv1 ** 4) * self.h_kv1

                # Tridiagonal 3x3 implicit solve for (v_soma, v_prox, v_dist) via Thomas algorithm
                d1 = (cs / dt_sub) + gls + K * gds + g_sp
                u1 = -g_sp
                r1 = (cs / dt_sub) * self.v_soma + gls * el + gds * v_dend_new.sum(axis=1) + i_s

                l2 = -g_sp
                d2 = (cp / dt_sub) + glp + g_sp + g_pd + g_na12 + g_kp
                u2 = -g_pd
                r2 = (cp / dt_sub) * self.v_ais_prox + glp * el + g_na12 * self.e_na + g_kp * self.e_k

                l3 = -g_pd
                d3 = (cd_ais / dt_sub) + gld_ais + g_pd + g_na16 + g_kv1
                r3 = (cd_ais / dt_sub) * self.v_ais + gld_ais * el + g_na16 * self.e_na + g_kv1 * self.e_k - self.w_a

                # Forward elimination
                m2 = l2 / d1
                d2p = d2 - m2 * u1
                r2p = r2 - m2 * r1
                m3 = l3 / d2p
                d3p = d3 - m3 * u2
                r3p = r3 - m3 * r2p

                # Back substitution
                v_dist_new = r3p / d3p
                v_prox_new = (r2p - u2 * v_dist_new) / d2p
                v_soma_new = (r1 - u1 * v_prox_new) / d1

                new_spk = (~self.in_spike) & (v_dist_new >= -10.0)
                self.in_spike = np.where(new_spk, True, np.where(v_dist_new <= -35.0, False, self.in_spike))
                spiked_any |= new_spk

                self.w_a = self.w_a + (dt_sub / max(1e-6, tau_w)) * (a_w * (v_dist_new - el) - self.w_a)
                self.w_a = np.where(new_spk, self.w_a + b_w, self.w_a)

                self.v_dend = v_dend_new
                self.v_soma = v_soma_new
                self.v_ais_prox = v_prox_new
                self.v_ais = v_dist_new

        return AISStepOutput(
            v_dend_mV=self.v_dend.copy(),
            v_soma_mV=self.v_soma.copy(),
            v_ais_mV=self.v_ais.copy(),
            v_ais_prox_mV=self.v_ais_prox.copy() if self.model_type == "two_region_ais" else None,
            spikes=spiked_any,
        )
