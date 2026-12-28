"""Compartmental nonlinearities, Jahr-Stevens NMDA block, and surrogate spike gradient."""
from __future__ import annotations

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
