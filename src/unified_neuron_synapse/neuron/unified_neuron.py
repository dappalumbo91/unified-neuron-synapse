"""Stage A: Unified Artificial Neuron v1 (P0 point-neuron baseline and K in {1, 2, 4}).

Implements:
- Canonical units: mV, ms, nS, pF, pA, mM.
- Conductance handoff: neuron computes I_{r,c} = g_{r,c} B_r(V_c) (V_c - E_r) and subtracts outward-positive current.
- Symmetric star axial coupling (dendrites <-> soma <-> AIS).
- Implicit Backward Euler passive coupled-compartment solver + controlled AdEx substepping at AIS.
- AIS-only spike initiation, exact timestamping, AIS-only reset & refractory hold while soma/dendrites/w_A continue integrating.
- Optional calibrated somatic AP propagation pulse; dendritic backpropagation disabled by default in v1.0.
- Reserved v1.1 graded_output() interface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from ..compartments.nonlinearities import dcaap_has_kinetics, dcaap_kinetic_step, dendritic_active_current, nmda_mg_block
from ..config import NeuronConfig, SolverConfig
from ..precision import coerce_precision_policy



def _minimal_na_nav_kinetics(
    v_mV: torch.Tensor,
    v_half_m: float = -38.0,
    k_m: float = 6.0,
    v_half_h: float = -60.0,
    k_h: float = 6.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Voltage-gated Na+ (m, h) steady-states and time constants (Phase 5C.6 minimal_na_ais)."""
    m_inf = torch.sigmoid(torch.clamp((v_mV - v_half_m) / k_m, -50.0, 50.0))
    tau_m = 0.06 + 0.14 / torch.cosh(torch.clamp((v_mV - v_half_m) / (2.0 * k_m), -30.0, 30.0))
    h_inf = torch.sigmoid(torch.clamp(-(v_mV - v_half_h) / k_h, -50.0, 50.0))
    tau_h = 0.35 + 4.5 / torch.cosh(torch.clamp((v_mV - v_half_h) / (2.0 * k_h), -30.0, 30.0))
    return m_inf, tau_m, h_inf, tau_h


def _minimal_na_kv_kinetics(
    v_mV: torch.Tensor,
    v_half_n: float = -32.0,
    k_n: float = 9.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Voltage-gated K+ (n) steady-state and time constant (Phase 5C.6 minimal_na_ais)."""
    n_inf = torch.sigmoid(torch.clamp((v_mV - v_half_n) / k_n, -50.0, 50.0))
    tau_n = 0.30 + 2.2 / torch.cosh(torch.clamp((v_mV - v_half_n) / (2.0 * k_n), -30.0, 30.0))
    return n_inf, tau_n


@dataclass
class NeuronStepOutput:
    v_mV: torch.Tensor              # [B, N_comp]
    w_ais_pA: torch.Tensor          # [B]
    spikes: torch.Tensor            # [B] bool
    spike_times_ms: torch.Tensor    # [B] float (NaN when no spike)
    t_ms: float


class UnifiedNeuronV1:
    """Reusable compartmental Unified Artificial Neuron v1."""

    def __init__(
        self,
        config: NeuronConfig | None = None,
        solver: SolverConfig | None = None,
        batch_size: int = 1,
        device: str | torch.device = "cpu",
        precision_policy=None,
    ) -> None:
        self.cfg = config or NeuronConfig()
        self.solver = solver or SolverConfig()
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        # Optional v0.8.0 precision policy; None keeps the legacy solver.dtype behavior.
        self.precision_policy = coerce_precision_policy(precision_policy)
        if self.precision_policy is None:
            self.dtype = torch.float64 if self.solver.dtype == "float64" else torch.float32
        else:
            # Mixed precision keeps all neuron state (incl. AdEx reset/substeps) in float64.
            self.dtype = self.precision_policy.state_dtype
        self.n_comp = self.cfg.num_compartments
        self.comp_names = self.cfg.compartment_names
        self.comp_to_idx: Dict[str, int] = {name: i for i, name in enumerate(self.comp_names)}
        self.spike_idx = 0 if self.cfg.point_neuron else self.n_comp - 1
        self.soma_idx = 0 if self.cfg.point_neuron else self.n_comp - 2

        # Build compartment parameter vectors [N_comp]
        c_list = []
        gl_list = []
        if self.cfg.point_neuron:
            c_list = [self.cfg.c_soma_pF]
            gl_list = [self.cfg.g_leak_soma_nS]
        else:
            for _ in range(self.cfg.num_dendrites):
                c_list.append(self.cfg.c_dend_pF)
                gl_list.append(self.cfg.g_leak_dend_nS)
            c_list.extend([self.cfg.c_soma_pF, self.cfg.c_ais_pF])
            gl_list.extend([self.cfg.g_leak_soma_nS, self.cfg.g_leak_ais_nS])

        self.C = torch.tensor(c_list, dtype=self.dtype, device=self.device)
        self.g_L = torch.tensor(gl_list, dtype=self.dtype, device=self.device)
        self.E_L = torch.full((self.n_comp,), self.cfg.e_leak_mV, dtype=self.dtype, device=self.device)

        # Symmetric axial coupling matrix G_ax [N_comp, N_comp]:
        # off-diagonal G_ax[c, q] = g_{cq} = g_{qc} > 0; diagonal G_ax[c, c] = -sum_q g_{cq}
        # so (G_ax @ V)_c = sum_q g_{cq} (V_q - V_c)
        G_ax = torch.zeros((self.n_comp, self.n_comp), dtype=self.dtype, device=self.device)
        if not self.cfg.point_neuron:
            s = self.soma_idx
            a = self.spike_idx
            for k in range(self.cfg.num_dendrites):
                g_ds = self.cfg.g_axial_dend_soma_nS
                G_ax[k, s] = g_ds
                G_ax[s, k] = g_ds
            g_sa = self.cfg.g_axial_soma_ais_nS
            G_ax[s, a] = g_sa
            G_ax[a, s] = g_sa
            for i in range(self.n_comp):
                G_ax[i, i] = -torch.sum(G_ax[i, :])
        self.G_ax = G_ax
        self.reset_state()

    def reset_state(self, v_init_mV: Optional[float] = None) -> None:
        v0 = self.cfg.e_leak_mV if v_init_mV is None else float(v_init_mV)
        self.v = torch.full((self.batch_size, self.n_comp), v0, dtype=self.dtype, device=self.device)
        self.w_a = torch.zeros((self.batch_size,), dtype=self.dtype, device=self.device)
        self.ref_remaining_ms = torch.zeros((self.batch_size,), dtype=self.dtype, device=self.device)
        self.soma_ap_g = torch.zeros((self.batch_size,), dtype=self.dtype, device=self.device)
        k_d = max(1, self.cfg.num_dendrites)
        self.dcaap_m = torch.zeros((self.batch_size, k_d), dtype=self.dtype, device=self.device)
        self.dcaap_h = torch.ones((self.batch_size, k_d), dtype=self.dtype, device=self.device)
        self.dcaap_r = torch.zeros((self.batch_size, k_d), dtype=self.dtype, device=self.device)
        self.dcaap_ref = torch.zeros((self.batch_size, k_d), dtype=self.dtype, device=self.device)
        if self.cfg.spike_mode == "minimal_na":
            v0_t = torch.full((self.batch_size,), v0, dtype=self.dtype, device=self.device)
            m0, _, h0, _ = _minimal_na_nav_kinetics(v0_t)
            n0, _ = _minimal_na_kv_kinetics(v0_t)
            self.m_na = m0
            self.h_na = h0
            self.n_k = n0
            self.in_spike = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        self.t_ms: float = 0.0

    def axial_currents_pA(self, v_mV: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return net axial current entering each compartment [B, N_comp] in pA.

        By symmetry g_{cq} = g_{qc}, the sum across compartments is identically 0.
        """
        v = self.v if v_mV is None else v_mV
        return v @ self.G_ax.T


    def _solve_star_schur(
        self,
        diag_vals: torch.Tensor,
        rhs: torch.Tensor,
        ais_clamped: torch.Tensor,
        ais_clamp_v: float,
    ) -> torch.Tensor:
        """Exact O(N) analytical Schur-complement solve for star-coupled (dendrites <-> soma <-> AIS).

        Eliminates 4x4 matrix construction and cuSOLVER torch.linalg.solve without any CPU-GPU sync.
        """
        if self.cfg.point_neuron:
            v0 = rhs[:, 0] / diag_vals[:, 0]
            return torch.where(ais_clamped, torch.full_like(v0, ais_clamp_v), v0).unsqueeze(-1)

        K = self.cfg.num_dendrites
        s = self.soma_idx
        a = self.spike_idx
        g_ds = self.cfg.g_axial_dend_soma_nS
        g_sa = self.cfg.g_axial_soma_ais_nS

        d_d = diag_vals[:, :K] + g_ds
        d_s = diag_vals[:, s] + (K * g_ds + g_sa)
        d_a = diag_vals[:, a] + g_sa

        alpha_a_free = rhs[:, a] / d_a
        beta_a_free = g_sa / d_a
        alpha_a = torch.where(ais_clamped, torch.full_like(alpha_a_free, ais_clamp_v), alpha_a_free)
        beta_a = torch.where(ais_clamped, torch.zeros_like(beta_a_free), beta_a_free)

        inv_d_d = 1.0 / d_d
        schur_s = d_s - (g_ds * g_ds) * inv_d_d.sum(dim=1) - g_sa * beta_a
        rhs_s = rhs[:, s] + g_ds * (rhs[:, :K] * inv_d_d).sum(dim=1) + g_sa * alpha_a
        v_s = rhs_s / schur_s

        v_d = (rhs[:, :K] + g_ds * v_s.unsqueeze(-1)) * inv_d_d
        v_a = alpha_a + beta_a * v_s
        return torch.cat([v_d, v_s.unsqueeze(-1), v_a.unsqueeze(-1)], dim=1)

    def step_fast(
        self,
        i_ext_pA: Optional[torch.Tensor] = None,
        g_ampa_nS: Optional[torch.Tensor] = None,
        g_nmda_nS: Optional[torch.Tensor] = None,
        g_gaba_a_nS: Optional[torch.Tensor] = None,
        dt_ms: Optional[float] = None,
        adex_enabled: bool = True,
        fixed_substeps: Optional[int] = None,
    ) -> NeuronStepOutput:
        """Synchronization-free, branchless analytical Schur-complement step (optimized for batched CUDA & CPU)."""
        dt = float(self.solver.dt_ms if dt_ms is None else dt_ms)
        if dt <= 0.0:
            raise ValueError(f"dt_ms must be > 0, got {dt}")

        B = self.batch_size
        N = self.n_comp
        idx_a = self.spike_idx

        i_ext = self._zero_comp() if i_ext_pA is None else i_ext_pA.to(device=self.device, dtype=self.dtype)
        g_ampa = self._zero_comp() if g_ampa_nS is None else g_ampa_nS.to(device=self.device, dtype=self.dtype)
        g_nmda_raw = self._zero_comp() if g_nmda_nS is None else g_nmda_nS.to(device=self.device, dtype=self.dtype)
        g_gaba = self._zero_comp() if g_gaba_a_nS is None else g_gaba_a_nS.to(device=self.device, dtype=self.dtype)

        b_nmda = nmda_mg_block(self.v, self.cfg.mg_mM)
        g_nmda = g_nmda_raw * b_nmda

        i_active = self._zero_comp()
        if not self.cfg.point_neuron and self.cfg.num_dendrites > 0 and self.cfg.dendritic_mode != "linear":
            if dcaap_has_kinetics(self.cfg):
                ia, self.dcaap_m, self.dcaap_h, self.dcaap_r, self.dcaap_ref = dcaap_kinetic_step(
                    self.v[:, : self.cfg.num_dendrites], self.dcaap_m, self.dcaap_h, self.dcaap_r, self.dcaap_ref, self.cfg, dt
                )
                i_active[:, : self.cfg.num_dendrites] = ia
            else:
                i_active[:, : self.cfg.num_dendrites] = dendritic_active_current(self.v[:, : self.cfg.num_dendrites], self.cfg)

        has_soma_ap = (not self.cfg.point_neuron) and (self.cfg.soma_ap_pulse_g_nS > 0.0)
        if has_soma_ap:
            self.soma_ap_g = self.soma_ap_g * math.exp(-dt / self.cfg.soma_ap_pulse_tau_ms)

        is_adex = bool(adex_enabled and self.cfg.spike_mode == "adex")
        is_lif = bool(adex_enabled and self.cfg.spike_mode == "lif")
        n_sub = int(fixed_substeps) if fixed_substeps is not None else (self.solver.adex_substeps if is_adex else 1)
        sub_dt = dt / n_sub

        spiked = torch.zeros((B,), dtype=torch.bool, device=self.device)
        spike_times = torch.full((B,), float("nan"), dtype=self.dtype, device=self.device)

        C_inv_dt = self.C / sub_dt
        g_L_E_L = self.g_L * self.E_L
        exp_w = math.exp(-sub_dt / self.cfg.tau_w_ais_ms)
        g_syn_tot_base = g_ampa + g_nmda + g_gaba
        g_syn_e_base = (
            g_ampa * self.cfg.e_ampa_mV
            + g_nmda * self.cfg.e_nmda_mV
            + g_gaba * self.cfg.e_gaba_a_mV
        )
        rhs_const = g_L_E_L.unsqueeze(0) + i_ext - i_active
        diag_base = (C_inv_dt + self.g_L).unsqueeze(0)
        thresh_v = self.cfg.v_peak_ais_mV if is_adex else self.cfg.v_thresh_ais_mV

        for sub in range(n_sub):
            t_sub_start = self.t_ms + sub * sub_dt
            is_ref = self.ref_remaining_ms > 0.0

            if has_soma_ap:
                g_syn_tot = g_syn_tot_base.clone()
                g_syn_e = g_syn_e_base.clone()
                g_syn_tot[:, self.soma_idx] = g_syn_tot[:, self.soma_idx] + self.soma_ap_g
                g_syn_e[:, self.soma_idx] = g_syn_e[:, self.soma_idx] + self.soma_ap_g * self.cfg.soma_ap_pulse_e_mV
            else:
                g_syn_tot = g_syn_tot_base
                g_syn_e = g_syn_e_base

            diag_vals = diag_base + g_syn_tot
            rhs = C_inv_dt.unsqueeze(0) * self.v + rhs_const + g_syn_e

            if is_adex:
                v_a = self.v[:, idx_a]
                arg = torch.clamp(
                    (v_a - self.cfg.v_thresh_ais_mV) / self.cfg.delta_t_ais_mV,
                    max=self.solver.adex_exp_clip_arg,
                )
                i_exp = self.g_L[idx_a] * self.cfg.delta_t_ais_mV * torch.exp(arg)
                i_adex_a = torch.where(is_ref, torch.zeros_like(i_exp), i_exp - self.w_a)
                rhs = rhs.clone()
                rhs[:, idx_a] = rhs[:, idx_a] + i_adex_a

            v_prev_a = self.v[:, idx_a]
            v_next = self._solve_star_schur(diag_vals, rhs, is_ref, self.cfg.v_reset_ais_mV)

            if adex_enabled and (not self.cfg.point_neuron):
                overshot = (~is_ref) & (v_next[:, idx_a] > self.cfg.v_peak_ais_mV)
                v_next_iso = self._solve_star_schur(diag_vals, rhs, overshot | is_ref, self.cfg.v_peak_ais_mV)
                v_a_clamped = torch.clamp(v_next[:, idx_a], max=self.cfg.v_peak_ais_mV + 50.0)
                v_next_iso = torch.cat([v_next_iso[:, :-1], v_a_clamped.unsqueeze(-1)], dim=1)
                v_next = torch.where(overshot.unsqueeze(-1), v_next_iso, v_next)

            if is_adex:
                v_a_mid = 0.5 * (v_prev_a + v_next[:, idx_a])
                w_inf = self.cfg.a_ais_nS * (v_a_mid - self.cfg.e_leak_mV)
                self.w_a = self.w_a * exp_w + w_inf * (1.0 - exp_w)

            self.ref_remaining_ms = torch.clamp(self.ref_remaining_ms - sub_dt, min=0.0)

            if is_adex or is_lif:
                crossed = (~is_ref) & (v_next[:, idx_a] >= thresh_v)
                dv = torch.clamp(v_next[:, idx_a] - v_prev_a, min=1e-12)
                frac = torch.clamp((thresh_v - v_prev_a) / dv, 0.0, 1.0)
                t_exact = t_sub_start + frac * sub_dt
                first_spike = crossed & (~spiked)
                spike_times = torch.where(first_spike, t_exact, spike_times)
                spiked = spiked | crossed

                v_a_reset = torch.where(crossed, torch.full_like(v_next[:, idx_a], self.cfg.v_reset_ais_mV), v_next[:, idx_a])
                if N > 1:
                    v_next = torch.cat([v_next[:, :-1], v_a_reset.unsqueeze(-1)], dim=1)
                else:
                    v_next = v_a_reset.unsqueeze(-1)
                if is_adex:
                    self.w_a = torch.where(crossed, self.w_a + self.cfg.b_ais_pA, self.w_a)
                self.ref_remaining_ms = torch.where(
                    crossed,
                    torch.full_like(self.ref_remaining_ms, self.cfg.t_ref_ms),
                    self.ref_remaining_ms,
                )
                if has_soma_ap:
                    self.soma_ap_g = torch.where(
                        crossed,
                        self.soma_ap_g + self.cfg.soma_ap_pulse_g_nS,
                        self.soma_ap_g,
                    )

            self.v = v_next

        self.t_ms += dt
        return NeuronStepOutput(
            v_mV=self.v,
            w_ais_pA=self.w_a,
            spikes=spiked,
            spike_times_ms=spike_times,
            t_ms=self.t_ms,
        )

    def step_sequence(
        self,
        g_ampa_seq_nS: torch.Tensor,
        dt_ms: Optional[float] = None,
        adex_enabled: bool = True,
        fixed_substeps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a full [T, B, N_comp] conductance sequence without intermediate host syncs or output cloning."""
        T = int(g_ampa_seq_nS.shape[0])
        spike_counts = torch.zeros((self.batch_size,), dtype=self.dtype, device=self.device)
        for t in range(T):
            out = self.step_fast(
                g_ampa_nS=g_ampa_seq_nS[t],
                dt_ms=dt_ms,
                adex_enabled=adex_enabled,
                fixed_substeps=fixed_substeps,
            )
            spike_counts = spike_counts + out.spikes.to(self.dtype)
        return self.v, spike_counts

    def graded_output(self) -> torch.Tensor:
        """Reserved for v1.1 (Decision 5: spike output only in executable v1.0)."""
        raise NotImplementedError("Graded output interface is reserved for v1.1; executable v1.0 emits discrete spikes.")

    def _zero_comp(self) -> torch.Tensor:
        return torch.zeros((self.batch_size, self.n_comp), dtype=self.dtype, device=self.device)

    def step(
        self,
        i_ext_pA: Optional[torch.Tensor] = None,
        g_ampa_nS: Optional[torch.Tensor] = None,
        g_nmda_nS: Optional[torch.Tensor] = None,
        g_gaba_a_nS: Optional[torch.Tensor] = None,
        dt_ms: Optional[float] = None,
        adex_enabled: bool = True,
    ) -> NeuronStepOutput:
        """Advance the neuron by one fixed timestep dt_ms (default: solver.dt_ms)."""
        dt = float(self.solver.dt_ms if dt_ms is None else dt_ms)
        if dt <= 0.0:
            raise ValueError(f"dt_ms must be > 0, got {dt}")

        B = self.batch_size
        N = self.n_comp
        idx_a = self.spike_idx

        i_ext = self._zero_comp() if i_ext_pA is None else i_ext_pA.to(device=self.device, dtype=self.dtype)
        g_ampa = self._zero_comp() if g_ampa_nS is None else g_ampa_nS.to(device=self.device, dtype=self.dtype)
        g_nmda_raw = self._zero_comp() if g_nmda_nS is None else g_nmda_nS.to(device=self.device, dtype=self.dtype)
        g_gaba = self._zero_comp() if g_gaba_a_nS is None else g_gaba_a_nS.to(device=self.device, dtype=self.dtype)

        # Evaluate instantaneous Jahr-Stevens NMDA Mg2+ block at start-of-step voltage (semi-implicit)
        b_nmda = nmda_mg_block(self.v, self.cfg.mg_mM)
        g_nmda = g_nmda_raw * b_nmda

        # Active dendritic current (outward-positive, subtracted in C dV/dt)
        i_active = self._zero_comp()
        if not self.cfg.point_neuron and self.cfg.num_dendrites > 0 and self.cfg.dendritic_mode != "linear":
            if dcaap_has_kinetics(self.cfg):
                ia, self.dcaap_m, self.dcaap_h, self.dcaap_r, self.dcaap_ref = dcaap_kinetic_step(
                    self.v[:, : self.cfg.num_dendrites], self.dcaap_m, self.dcaap_h, self.dcaap_r, self.dcaap_ref, self.cfg, dt
                )
                i_active[:, : self.cfg.num_dendrites] = ia
            else:
                i_active[:, : self.cfg.num_dendrites] = dendritic_active_current(self.v[:, : self.cfg.num_dendrites], self.cfg)

        # Optional calibrated somatic AP propagation conductance pulse (decays exponentially)
        if not self.cfg.point_neuron and self.cfg.soma_ap_pulse_g_nS > 0.0:
            decay_ap = math.exp(-dt / self.cfg.soma_ap_pulse_tau_ms)
            self.soma_ap_g = self.soma_ap_g * decay_ap

        # Opt-in Phase 5C.7 minimal_na AIS path (untouched when spike_mode != "minimal_na")
        if adex_enabled and self.cfg.spike_mode == "minimal_na":
            return self._step_minimal_na(dt, i_ext, g_ampa, g_nmda, g_gaba, i_active)

        # Determine whether AIS needs AdEx substepping
        is_adex = bool(adex_enabled and self.cfg.spike_mode == "adex")
        is_lif = bool(adex_enabled and self.cfg.spike_mode == "lif")
        near_thresh = bool(is_adex and torch.any(self.v[:, idx_a] > (self.cfg.v_thresh_ais_mV - 6.0 * self.cfg.delta_t_ais_mV)))
        n_sub = self.solver.adex_substeps if near_thresh else 1
        sub_dt = dt / n_sub

        spiked = torch.zeros((B,), dtype=torch.bool, device=self.device)
        spike_times = torch.full((B,), float("nan"), dtype=self.dtype, device=self.device)

        eye = torch.eye(N, dtype=self.dtype, device=self.device).unsqueeze(0)
        C_inv_dt = self.C / sub_dt  # [N]
        exp_w = math.exp(-sub_dt / self.cfg.tau_w_ais_ms)

        for sub in range(n_sub):
            t_sub_start = self.t_ms + sub * sub_dt
            is_ref = self.ref_remaining_ms > 0.0

            # Total synaptic conductance and reversal-weighted current per compartment
            g_syn_tot = g_ampa + g_nmda + g_gaba  # [B, N]
            g_syn_e = (
                g_ampa * self.cfg.e_ampa_mV
                + g_nmda * self.cfg.e_nmda_mV
                + g_gaba * self.cfg.e_gaba_a_mV
            )
            if not self.cfg.point_neuron and self.cfg.soma_ap_pulse_g_nS > 0.0:
                g_syn_tot = g_syn_tot.clone()
                g_syn_e = g_syn_e.clone()
                g_syn_tot[:, self.soma_idx] = g_syn_tot[:, self.soma_idx] + self.soma_ap_g
                g_syn_e[:, self.soma_idx] = g_syn_e[:, self.soma_idx] + self.soma_ap_g * self.cfg.soma_ap_pulse_e_mV

            # AdEx exponential current (inward, added to RHS) and adaptation w_a (outward, subtracted)
            i_adex_in = torch.zeros((B, N), dtype=self.dtype, device=self.device)
            if is_adex:
                v_a = self.v[:, idx_a]
                arg = torch.clamp(
                    (v_a - self.cfg.v_thresh_ais_mV) / self.cfg.delta_t_ais_mV,
                    max=self.solver.adex_exp_clip_arg,
                )
                i_exp = self.g_L[idx_a] * self.cfg.delta_t_ais_mV * torch.exp(arg)
                i_adex_in[:, idx_a] = torch.where(is_ref, torch.zeros_like(i_exp), i_exp - self.w_a)

            # Build Backward Euler linear system: A V^{n+1} = rhs
            # (C/dt + g_L + g_syn_tot) V_c - sum_q g_{cq} V_q = (C/dt) V_c^n + g_L E_L + g_syn_e + I_ext - I_active + I_adex_in
            diag_vals = C_inv_dt.unsqueeze(0) + self.g_L.unsqueeze(0) + g_syn_tot  # [B, N]
            A = -self.G_ax.unsqueeze(0).expand(B, N, N).clone()
            # Note: G_ax diagonal is -sum g_cq, so -G_ax diagonal is +sum g_cq; add diag_vals to diagonal
            A = A + torch.diag_embed(diag_vals)
            rhs = (
                C_inv_dt.unsqueeze(0) * self.v
                + (self.g_L * self.E_L).unsqueeze(0)
                + g_syn_e
                + i_ext
                - i_active
                + i_adex_in
            )

            # If any batch element is refractory at AIS, clamp AIS equation to V_A^{n+1} = V_reset
            # while soma and dendrites continue integrating against V_A = V_reset!
            if torch.any(is_ref):
                ref_mask = is_ref
                A[ref_mask, idx_a, :] = 0.0
                A[ref_mask, idx_a, idx_a] = 1.0
                rhs[ref_mask, idx_a] = self.cfg.v_reset_ais_mV

            v_prev_a = self.v[:, idx_a].clone()
            v_next = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)

            # Isolate suprathreshold AdEx blowup above V_peak so unphysical V_A >> V_peak
            # cannot drag V_soma via axial coupling on the spike-crossing substep.
            if adex_enabled and (not self.cfg.point_neuron):
                overshot = (~is_ref) & (v_next[:, idx_a] > self.cfg.v_peak_ais_mV)
                if torch.any(overshot):
                    A_iso = A.clone()
                    rhs_iso = rhs.clone()
                    A_iso[overshot, idx_a, :] = 0.0
                    A_iso[overshot, idx_a, idx_a] = 1.0
                    rhs_iso[overshot, idx_a] = self.cfg.v_peak_ais_mV
                    v_next_iso = torch.linalg.solve(A_iso, rhs_iso.unsqueeze(-1)).squeeze(-1)
                    # Preserve true crossing value for timestamp interpolation while keeping soma/dendrites physical
                    v_next_iso[overshot, idx_a] = torch.clamp(v_next[overshot, idx_a], max=self.cfg.v_peak_ais_mV + 50.0)
                    v_next = torch.where(overshot.unsqueeze(-1), v_next_iso, v_next)

            # Exact exponential update for adaptation w_a (continues evolving during refractory!)
            if is_adex:
                v_a_mid = 0.5 * (v_prev_a + v_next[:, idx_a])
                w_inf = self.cfg.a_ais_nS * (v_a_mid - self.cfg.e_leak_mV)
                self.w_a = self.w_a * exp_w + w_inf * (1.0 - exp_w)

            # Decrement refractory timer
            self.ref_remaining_ms = torch.clamp(self.ref_remaining_ms - sub_dt, min=0.0)

            # Threshold crossing detection at AIS only
            if is_adex or is_lif:
                thresh_v = self.cfg.v_peak_ais_mV if is_adex else self.cfg.v_thresh_ais_mV
                crossed = (~is_ref) & (v_next[:, idx_a] >= thresh_v)
                if torch.any(crossed):
                    # Linear interpolation for exact spike timestamp within substep
                    dv = torch.clamp(v_next[:, idx_a] - v_prev_a, min=1e-12)
                    frac = torch.clamp((thresh_v - v_prev_a) / dv, 0.0, 1.0)
                    t_exact = t_sub_start + frac * sub_dt
                    first_spike = crossed & (~spiked)
                    spike_times = torch.where(first_spike, t_exact, spike_times)
                    spiked = spiked | crossed

                    # Reset AIS ONLY (never reset soma or dendrites!)
                    v_next[crossed, idx_a] = self.cfg.v_reset_ais_mV
                    if is_adex:
                        self.w_a = torch.where(crossed, self.w_a + self.cfg.b_ais_pA, self.w_a)
                    self.ref_remaining_ms = torch.where(
                        crossed,
                        torch.full_like(self.ref_remaining_ms, self.cfg.t_ref_ms),
                        self.ref_remaining_ms,
                    )
                    if not self.cfg.point_neuron and self.cfg.soma_ap_pulse_g_nS > 0.0:
                        self.soma_ap_g = torch.where(
                            crossed,
                            self.soma_ap_g + self.cfg.soma_ap_pulse_g_nS,
                            self.soma_ap_g,
                        )

            self.v = v_next

        self.t_ms += dt
        return NeuronStepOutput(
            v_mV=self.v.clone(),
            w_ais_pA=self.w_a.clone(),
            spikes=spiked,
            spike_times_ms=spike_times,
            t_ms=self.t_ms,
        )

    def _step_minimal_na(
        self,
        dt: float,
        i_ext: torch.Tensor,
        g_ampa: torch.Tensor,
        g_nmda: torch.Tensor,
        g_gaba: torch.Tensor,
        i_active: torch.Tensor,
    ) -> NeuronStepOutput:
        """Opt-in Phase 5C.7 minimal_na AIS solver (exact 5C.6 minimal_na_ais equations in PyTorch)."""
        B = self.batch_size
        N = self.n_comp
        idx_a = self.spike_idx
        n_sub = int(self.cfg.minimal_na_substeps)
        sub_dt = dt / n_sub
        C_inv_dt = self.C / sub_dt
        exp_w = math.exp(-sub_dt / self.cfg.tau_w_ais_ms)

        g_syn_tot_base = g_ampa + g_nmda + g_gaba
        g_syn_e_base = (
            g_ampa * self.cfg.e_ampa_mV
            + g_nmda * self.cfg.e_nmda_mV
            + g_gaba * self.cfg.e_gaba_a_mV
        )
        rhs_const = (self.g_L * self.E_L).unsqueeze(0) + g_syn_e_base + i_ext - i_active
        diag_base = C_inv_dt.unsqueeze(0) + self.g_L.unsqueeze(0) + g_syn_tot_base

        spiked = torch.zeros((B,), dtype=torch.bool, device=self.device)
        spike_times = torch.full((B,), float("nan"), dtype=self.dtype, device=self.device)
        no_clamp = torch.zeros((B,), dtype=torch.bool, device=self.device)

        g_na_max = 900.0
        e_na = 55.0
        g_k_max = 280.0
        e_k = -85.0

        for sub in range(n_sub):
            t_sub_start = self.t_ms + sub * sub_dt
            v_a = self.v[:, idx_a]

            g_na = g_na_max * (self.m_na ** 3) * self.h_na
            g_k = g_k_max * (self.n_k ** 4)

            diag_vals = diag_base.clone()
            diag_vals[:, idx_a] = diag_vals[:, idx_a] + g_na + g_k
            rhs = C_inv_dt.unsqueeze(0) * self.v + rhs_const
            rhs[:, idx_a] = rhs[:, idx_a] + g_na * e_na + g_k * e_k - self.w_a

            v_prev_a = v_a
            v_next = self._solve_star_schur(diag_vals, rhs, no_clamp, 0.0)
            v_a_new = v_next[:, idx_a]

            # Update Na/K gates via exact exponential Euler at midpoint voltage
            v_mid = 0.5 * (v_prev_a + v_a_new)
            m_inf, tau_m, h_inf, tau_h = _minimal_na_nav_kinetics(v_mid)
            n_inf, tau_n = _minimal_na_kv_kinetics(v_mid)
            self.m_na = m_inf + (self.m_na - m_inf) * torch.exp(-sub_dt / tau_m)
            self.h_na = h_inf + (self.h_na - h_inf) * torch.exp(-sub_dt / tau_h)
            self.n_k = n_inf + (self.n_k - n_inf) * torch.exp(-sub_dt / tau_n)

            # Update adaptation w_a
            w_inf = self.cfg.a_ais_nS * (v_mid - self.cfg.e_leak_mV)
            self.w_a = self.w_a * exp_w + w_inf * (1.0 - exp_w)

            # Hysteresis spike detection at AIS (no hard voltage reset)
            crossed = (~self.in_spike) & (v_a_new >= -10.0)
            if torch.any(crossed):
                dv = v_a_new - v_prev_a
                safe_dv = torch.where(torch.abs(dv) > 1e-12, dv, torch.ones_like(dv))
                frac = torch.clamp((-10.0 - v_prev_a) / safe_dv, 0.0, 1.0)
                t_exact = t_sub_start + frac * sub_dt
                first_spike = crossed & (~spiked)
                spike_times = torch.where(first_spike, t_exact, spike_times)
                spiked = spiked | crossed
                self.w_a = torch.where(crossed, self.w_a + self.cfg.b_ais_pA, self.w_a)
                self.in_spike = self.in_spike | crossed

            rearmed = self.in_spike & (v_a_new <= -35.0)
            if torch.any(rearmed):
                self.in_spike = self.in_spike & (~rearmed)

            self.v = v_next

        self.t_ms += dt
        return NeuronStepOutput(
            v_mV=self.v.clone(),
            w_ais_pA=self.w_a.clone(),
            spikes=spiked,
            spike_times_ms=spike_times,
            t_ms=self.t_ms,
        )
