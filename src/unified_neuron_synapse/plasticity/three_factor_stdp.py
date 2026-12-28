"""Pluggable three-factor reward/teaching-modulated pair-based STDP with eligibility traces (Decision 11).

Strictly independent of short-term synaptic dynamics (u, x): never mutates STP state.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from ..config import PlasticityConfig


class ThreeFactorSTDP:
    """Three-factor pair-based STDP eligibility module."""

    def __init__(
        self,
        config: PlasticityConfig | None = None,
        num_synapses: int = 1,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = config or PlasticityConfig()
        self.num_synapses = int(num_synapses)
        self.dtype = dtype
        self.device = torch.device(device)
        self.reset_state()

    def reset_state(self) -> None:
        E = self.num_synapses
        self.p = torch.zeros((E,), dtype=self.dtype, device=self.device)
        self.r = torch.zeros((E,), dtype=self.dtype, device=self.device)
        self.e = torch.zeros((E,), dtype=self.dtype, device=self.device)

    def step_decay(self, dt_ms: float) -> None:
        """Exact exponential decay of (p, r, e) between events."""
        if dt_ms <= 0.0:
            return
        self.p = self.p * math.exp(-dt_ms / self.cfg.tau_pre_ms)
        self.r = self.r * math.exp(-dt_ms / self.cfg.tau_post_ms)
        self.e = self.e * math.exp(-dt_ms / self.cfg.tau_e_ms)

    def on_pre_spikes(self, pre_mask: torch.Tensor) -> None:
        """At presynaptic spike: e <- e - A_- * r, THEN p <- p + 1."""
        m = pre_mask.to(device=self.device, dtype=torch.bool)
        if torch.any(m):
            self.e = torch.where(m, self.e - self.cfg.a_minus * self.r, self.e)
            self.p = torch.where(m, self.p + 1.0, self.p)

    def on_post_spikes(self, post_mask: torch.Tensor) -> None:
        """At postsynaptic spike: e <- e + A_+ * p, THEN r <- r + 1."""
        m = post_mask.to(device=self.device, dtype=torch.bool)
        if torch.any(m):
            self.e = torch.where(m, self.e + self.cfg.a_plus * self.p, self.e)
            self.r = torch.where(m, self.r + 1.0, self.r)

    def apply_modulator(self, weights: torch.Tensor, delta: float) -> torch.Tensor:
        """Apply signed teaching/reward-prediction signal delta: w <- clip(w + eta * delta * e, w_min, w_max)."""
        if not self.cfg.enabled:
            return weights
        updated = weights + (self.cfg.eta * float(delta)) * self.e
        return torch.clamp(updated, min=self.cfg.w_min, max=self.cfg.w_max)
