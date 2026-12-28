"""Pluggable three-factor reward/teaching-modulated pair-based STDP with eligibility traces (Decision 11).

Strictly independent of short-term synaptic dynamics (u, x): never mutates STP state.

Event Timing Contract (v0.6.1):
- Presynaptic STDP trace updates and LTD pairing occur at the effective synaptic arrival time
  t_arrival = t_emit + delay_ms, NOT at soma emission time t_emit.
- Postsynaptic STDP trace updates and LTP pairing occur at postsynaptic spike time t_post.
- Within any step (t_ms, t_ms + dt_ms], events are processed in exact chronological order with
  exact exponential decay between sub-step timestamps.
- Simultaneous events (|t_arrival - t_post| <= 1e-12 ms) evaluate eligibility updates against
  pre-event traces (p_before, r_before) before incrementing (p, r), ensuring symmetric neutral
  handling at exact Delta_t = 0.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch

from ..config import PlasticityConfig
from ..precision import check_online_learning_allowed, coerce_precision_policy


class ThreeFactorSTDP:
    """Three-factor pair-based STDP eligibility module with delayed-arrival event queue."""

    def __init__(
        self,
        config: PlasticityConfig | None = None,
        num_synapses: int = 1,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
        precision_policy=None,
    ) -> None:
        self.cfg = config or PlasticityConfig()
        self.num_synapses = int(num_synapses)
        # Optional v0.8.0 precision policy; None keeps the legacy dtype argument.
        self.precision_policy = coerce_precision_policy(precision_policy)
        self.dtype = dtype if self.precision_policy is None else self.precision_policy.state_dtype
        self.device = torch.device(device)
        self.reset_state()

    def reset_state(self) -> None:
        E = self.num_synapses
        self.p = torch.zeros((E,), dtype=self.dtype, device=self.device)
        self.r = torch.zeros((E,), dtype=self.dtype, device=self.device)
        self.e = torch.zeros((E,), dtype=self.dtype, device=self.device)
        self._pre_queue: List[Tuple[float, int]] = []
        self.t_ms: float = 0.0

    @property
    def pending_pre_arrivals(self) -> int:
        """Number of in-flight delayed presynaptic arrival events currently queued."""
        return len(self._pre_queue)

    def enqueue_pre_spike(self, edge_idx: int, t_emit_ms: float, delay_ms: float = 0.0) -> float:
        """Queue a presynaptic spike emitted at t_emit_ms to arrive at t_arrival = t_emit_ms + delay_ms."""
        d = float(delay_ms)
        if d < 0.0:
            raise ValueError(f"delay_ms must be >= 0, got {d}")
        if not (0 <= int(edge_idx) < self.num_synapses):
            raise ValueError(f"edge_idx {edge_idx} out of range 0..{self.num_synapses - 1}")
        t_arr = float(t_emit_ms) + d
        self._pre_queue.append((t_arr, int(edge_idx)))
        return t_arr

    def step_decay(self, dt_ms: float) -> None:
        """Exact exponential decay of (p, r, e) between events."""
        if dt_ms <= 0.0:
            return
        self.p = self.p * math.exp(-dt_ms / self.cfg.tau_pre_ms)
        self.r = self.r * math.exp(-dt_ms / self.cfg.tau_post_ms)
        self.e = self.e * math.exp(-dt_ms / self.cfg.tau_e_ms)

    def on_pre_spikes(self, pre_mask: torch.Tensor) -> None:
        """At presynaptic arrival: e <- e - A_- * r, THEN p <- p + 1."""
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

    def step_events(
        self,
        dt_ms: float,
        pre_arrival_events: Optional[Sequence[Tuple[float, int]]] = None,
        post_spike_events: Optional[Sequence[Tuple[float, int]]] = None,
    ) -> None:
        """Advance (p, r, e) across (t_ms, t_ms + dt_ms] processing pre-arrivals and post-spikes in exact time order.

        Parameters
        ----------
        dt_ms:
            Step duration in ms.
        pre_arrival_events:
            Optional list of (t_arrival_ms, edge_idx) events already delayed once by DynamicSynapseV1.
            Combined with any due events from `self._pre_queue`.
        post_spike_events:
            Optional list of (t_post_ms, edge_idx) postsynaptic spike events in this step.
        """
        dt = float(dt_ms)
        if dt < 0.0:
            raise ValueError(f"dt_ms must be >= 0, got {dt}")
        t_start = self.t_ms
        t_end = t_start + dt
        tol = 1e-12

        # Collect due pre-arrival events from internal queue + externally provided arrivals
        events: List[Tuple[float, int, int]] = []  # (timestamp, kind: 0=pre, 1=post, edge_idx)
        if self._pre_queue:
            remaining: List[Tuple[float, int]] = []
            for t_arr, e_idx in self._pre_queue:
                if t_arr <= t_end + tol:
                    events.append((max(t_start, min(t_end, t_arr)), 0, e_idx))
                else:
                    remaining.append((t_arr, e_idx))
            self._pre_queue = remaining

        if pre_arrival_events:
            for t_arr, e_idx in pre_arrival_events:
                t_clamped = max(t_start, min(t_end, float(t_arr)))
                events.append((t_clamped, 0, int(e_idx)))

        if post_spike_events:
            for t_post, e_idx in post_spike_events:
                t_clamped = max(t_start, min(t_end, float(t_post)))
                events.append((t_clamped, 1, int(e_idx)))

        if not events:
            self.step_decay(dt)
            self.t_ms = t_end
            return

        events.sort(key=lambda item: (item[0], item[1], item[2]))

        t_cur = t_start
        i = 0
        n = len(events)
        while i < n:
            t_ev = events[i][0]
            if t_ev > t_cur:
                self.step_decay(t_ev - t_cur)
                t_cur = t_ev

            # Gather all events simultaneous at t_ev (within tol)
            j = i + 1
            while j < n and abs(events[j][0] - t_ev) <= tol:
                j += 1

            pre_counts = torch.zeros((self.num_synapses,), dtype=self.dtype, device=self.device)
            post_counts = torch.zeros((self.num_synapses,), dtype=self.dtype, device=self.device)
            for k in range(i, j):
                _, kind, e_idx = events[k]
                if kind == 0:
                    pre_counts[e_idx] = pre_counts[e_idx] + 1.0
                else:
                    post_counts[e_idx] = post_counts[e_idx] + 1.0

            # Symmetric simultaneous update using pre-event traces (p_before, r_before)
            p_before = self.p.clone()
            r_before = self.r.clone()
            if torch.any(pre_counts > 0.0):
                self.e = self.e - self.cfg.a_minus * r_before * pre_counts
            if torch.any(post_counts > 0.0):
                self.e = self.e + self.cfg.a_plus * p_before * post_counts
            if torch.any(pre_counts > 0.0):
                self.p = self.p + pre_counts
            if torch.any(post_counts > 0.0):
                self.r = self.r + post_counts

            i = j

        if t_end > t_cur:
            self.step_decay(t_end - t_cur)
        self.t_ms = t_end

    def apply_modulator(
        self,
        weights: torch.Tensor,
        delta: float,
        subthreshold_e: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply signed teaching/reward-prediction signal delta: w <- clip(w + eta * delta * e_eff, w_min, w_max).

        Optional v0.7.1 silent-output deadlock guards (disabled by default):
        - subthreshold_e: voltage-gated subthreshold eligibility substituted ONLY where e == 0 and delta > 0.
        - cfg.e_clip: symmetric bound on effective eligibility magnitude to prevent single-trial collapse.
        """
        if not self.cfg.enabled:
            return weights
        check_online_learning_allowed(getattr(self, "precision_policy", None))
        e_eff = self.e
        if subthreshold_e is not None and float(delta) > 0.0:
            sub = subthreshold_e.to(device=self.device, dtype=self.dtype)
            e_eff = torch.where(e_eff == 0.0, sub, e_eff)
        if self.cfg.e_clip is not None:
            e_eff = torch.clamp(e_eff, min=-self.cfg.e_clip, max=self.cfg.e_clip)
        updated = weights + (self.cfg.eta * float(delta)) * e_eff
        return torch.clamp(updated, min=self.cfg.w_min, max=self.cfg.w_max)
