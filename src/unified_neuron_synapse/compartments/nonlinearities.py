"""Compartmental nonlinearities, Jahr-Stevens NMDA block, and surrogate spike gradient."""
from __future__ import annotations

import math
from typing import Tuple

import torch

from ..config import NeuronConfig


def nmda_mg_block(v_mV: torch.Tensor, mg_mM: float = 1.0) -> torch.Tensor:
    """Jahr-Stevens (1990) instantaneous voltage-dependent NMDA Mg2+ block.

    B(V) = 1 / (1 + ([Mg2+]_o / 3.57) * exp(-0.062 * V))
    Voltage in mV, [Mg2+]_o in mM.
    """
    if mg_mM == 0.0:
        return torch.ones_like(v_mV)
    arg = torch.clamp(-0.062 * v_mV, min=-40.0, max=40.0)
    return 1.0 / (1.0 + (mg_mM / 3.57) * torch.exp(arg))


def dendritic_active_current(v_dend_mV: torch.Tensor, cfg: NeuronConfig) -> torch.Tensor:
    """Return outward-positive active dendritic current I_active (pA).

    Inward excitatory dendritic spikes have negative I_active so subtracting
    I_active in C dV/dt produces depolarization.
    """
    if cfg.dendritic_mode == "linear":
        return torch.zeros_like(v_dend_mV)
    if cfg.dendritic_mode == "gidon_dcaap":
        # Smooth graded bell-shaped Ca2+ dCaAP active above v_thresh, peaking at v_thresh + v_width
        x = torch.clamp((v_dend_mV - cfg.dcaap_v_thresh_mV) / cfg.dcaap_v_width_mV, min=0.0)
        gate = x * torch.exp(1.0 - x)
        gate = torch.where(v_dend_mV > cfg.dcaap_v_thresh_mV, gate, torch.zeros_like(gate))
        return -cfg.dcaap_i_max_pA * gate
    if cfg.dendritic_mode == "gooch_na":
        # Propagating Na+-like inward dendritic spike current
        s = torch.sigmoid((v_dend_mV - cfg.na_v_half_mV) / cfg.na_slope_mV)
        return -cfg.na_g_max_nS * s * (cfg.na_e_rev_mV - v_dend_mV)
    raise ValueError(f"Unknown dendritic_mode: {cfg.dendritic_mode}")


def dcaap_has_kinetics(cfg: NeuronConfig) -> bool:
    return bool(
        cfg.dendritic_mode == "gidon_dcaap"
        and (
            cfg.dcaap_use_m_kinetics
            or cfg.dcaap_use_h_inactivation
            or cfg.dcaap_use_repol_current
            or cfg.dcaap_use_refractory
        )
    )


def dcaap_kinetic_step(
    v_dend_mV: torch.Tensor,
    m: torch.Tensor,
    h: torch.Tensor,
    r: torch.Tensor,
    ref_d: torch.Tensor,
    cfg: NeuronConfig,
    dt_ms: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opt-in kinetic gidon_dcaap step returning outward-positive I_active (pA) and updated states.
    When all 4 kinetic flags are False, reduces identically to static dendritic_active_current()."""
    x = torch.clamp((v_dend_mV - cfg.dcaap_v_thresh_mV) / cfg.dcaap_v_width_mV, min=0.0)
    gate_inf = x * torch.exp(1.0 - x)
    gate_inf = torch.where(v_dend_mV > cfg.dcaap_v_thresh_mV, gate_inf, torch.zeros_like(gate_inf))

    # 1. Activation kinetics m(t)
    if cfg.dcaap_use_m_kinetics:
        em = math.exp(-dt_ms / max(1e-6, cfg.dcaap_tau_m_ms))
        m_new = gate_inf + (m - gate_inf) * em
        m_eff = m_new
    else:
        m_new = m
        m_eff = gate_inf

    # 2. Inactivation state h(t) with asymmetric inact/recovery time constants
    if cfg.dcaap_use_h_inactivation:
        h_inf = torch.sigmoid(-(v_dend_mV - cfg.dcaap_h_v_half_mV) / max(1e-6, cfg.dcaap_h_slope_mV))
        eh_in = math.exp(-dt_ms / max(1e-6, cfg.dcaap_tau_h_inact_ms))
        eh_rec = math.exp(-dt_ms / max(1e-6, cfg.dcaap_tau_h_rec_ms))
        eh = torch.where(h_inf < h, torch.full_like(h, eh_in), torch.full_like(h, eh_rec))
        h_new = h_inf + (h - h_inf) * eh
        h_eff = h_new
    else:
        h_new = h
        h_eff = torch.ones_like(v_dend_mV)

    # 4. Recovery / refractory dynamics ref_d(t)
    if cfg.dcaap_use_refractory:
        active_evt = (gate_inf > 0.3) & (m_eff > 0.3)
        er_on = math.exp(-dt_ms / 4.0)
        er_off = math.exp(-dt_ms / max(1e-6, cfg.dcaap_tau_ref_ms))
        ref_on = 1.0 + (ref_d - 1.0) * er_on
        ref_off = ref_d * er_off
        ref_new = torch.where(active_evt, ref_on, ref_off)
        ref_scale = torch.clamp(1.0 - cfg.dcaap_ref_gain * ref_d, min=0.0)
    else:
        ref_new = ref_d
        ref_scale = torch.ones_like(v_dend_mV)

    # 3. Separately parameterized repolarization conductance current (outward-positive)
    if cfg.dcaap_use_repol_current:
        er = math.exp(-dt_ms / max(1e-6, cfg.dcaap_tau_r_ms))
        r_new = m_eff + (r - m_eff) * er
        i_repol = cfg.dcaap_g_repol_nS * r_new * (v_dend_mV - cfg.dcaap_e_repol_mV)
    else:
        r_new = r
        i_repol = torch.zeros_like(v_dend_mV)

    i_inward = -cfg.dcaap_i_max_pA * m_eff * h_eff * ref_scale
    return i_inward + i_repol, m_new, h_new, r_new, ref_new


class _FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v_shifted: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        ctx.save_for_backward(v_shifted)
        ctx.beta = beta
        return (v_shifted >= 0.0).to(v_shifted.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (v_shifted,) = ctx.saved_tensors
        beta = ctx.beta
        denom = (1.0 + beta * torch.abs(v_shifted)) ** 2
        return grad_output * (beta / denom), None


def surrogate_spike(v_shifted: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Heaviside spike forward with fast-sigmoid surrogate gradient backward."""
    return _FastSigmoidSpike.apply(v_shifted, beta)
