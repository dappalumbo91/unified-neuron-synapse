"""Stage B: Dynamic Synapse v1 (Tsodyks-Markram STP, delayed release-time weight capture, conductance handoff).

Event Timeline (v0.6.1 explicit contract):
- t_emit: Presynaptic soma/AIS spike emission timestamp.
- t_release_capture == t_emit: Presynaptic STP (u, x) update, release q = u^+ x^-, and long-term
  weight w_e capture occur at t_emit (Approved Decisions 2 & 4).
- t_arrival = t_emit + delay_ms: Effective presynaptic arrival time at the postsynaptic synapse
  where receptor conductance updates and ThreeFactorSTDP pre-spike trace/pairing occur.
  delay_ms is applied once and only once when enqueuing DelayedReleaseEvent.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ..config import SolverConfig, SynapseConfig
from ..precision import coerce_precision_policy


@dataclass
class DelayedReleaseEvent:
    t_arrival_ms: float
    edge_idx: int
    q_release: float
    w_captured: float
    t_emit_ms: float = 0.0


class DynamicSynapseV1:
    """Reusable Dynamic Synapse v1 bank of E synapses sharing a SynapseConfig profile."""

    def __init__(
        self,
        config: SynapseConfig | None = None,
        solver: SolverConfig | None = None,
        num_synapses: int = 1,
        device: str | torch.device = "cpu",
        precision_policy=None,
    ) -> None:
        self.cfg = config or SynapseConfig()
        self.solver = solver or SolverConfig()
        self.num_synapses = int(num_synapses)
        self.device = torch.device(device)
        # Optional v0.8.0 precision policy; None keeps the legacy solver.dtype behavior.
        self.precision_policy = coerce_precision_policy(precision_policy)
        if self.precision_policy is None:
            self.dtype = torch.float64 if self.solver.dtype == "float64" else torch.float32
            self.buffer_dtype = self.dtype
        else:
            # Master weights and STP (u, x) use the policy state dtype (float64 unless
            # float32_inference_only); passive receptor buffers may be float32 in mixed mode.
            self.dtype = self.precision_policy.state_dtype
            self.buffer_dtype = self.precision_policy.synaptic_buffer_dtype

        if self.cfg.delay_ms < self.solver.dt_ms - 1e-12:
            raise ValueError(f"Minimum delay rule violated: delay_ms ({self.cfg.delay_ms}) < dt_ms ({self.solver.dt_ms})")

        # Peak-normalization factor for bi-exponential receptor kernel
        if self.cfg.tau_rise_ms > 0.0:
            tr = self.cfg.tau_rise_ms
            td = self.cfg.tau_decay_ms
            t_peak = (tr * td / (td - tr)) * math.log(td / tr)
            self._biexp_norm = 1.0 / (math.exp(-t_peak / td) - math.exp(-t_peak / tr))
        else:
            self._biexp_norm = 1.0

        # Opt-in Phase 5C.7 co-localized NMDA bi-exponential normalization
        self._has_nmda = self.cfg.g_bar_nmda_nS > 0.0
        if self._has_nmda and self.cfg.tau_rise_nmda_ms > 0.0:
            tr_n = self.cfg.tau_rise_nmda_ms
            td_n = self.cfg.tau_decay_nmda_ms
            t_pk_n = (tr_n * td_n / (td_n - tr_n)) * math.log(td_n / tr_n)
            self._biexp_norm_nmda = 1.0 / (math.exp(-t_pk_n / td_n) - math.exp(-t_pk_n / tr_n))
        else:
            self._biexp_norm_nmda = 1.0

        self.reset_state()

    def reset_state(self) -> None:
        E = self.num_synapses
        self.w = torch.full((E,), self.cfg.w_init, dtype=self.dtype, device=self.device)
        self.u = torch.full((E,), self.cfg.u_baseline, dtype=self.dtype, device=self.device)
        self.x = torch.ones((E,), dtype=self.dtype, device=self.device)
        self.last_stp_t_ms = torch.zeros((E,), dtype=self.dtype, device=self.device)

        # Unweighted receptor state s (for inspection) and release-weight-captured state s_w
        bd = getattr(self, "buffer_dtype", self.dtype)
        self.s_decay = torch.zeros((E,), dtype=bd, device=self.device)
        self.s_rise = torch.zeros((E,), dtype=bd, device=self.device)
        self.sw_decay = torch.zeros((E,), dtype=bd, device=self.device)
        self.sw_rise = torch.zeros((E,), dtype=bd, device=self.device)
        if self._has_nmda:
            self.sw_nmda_decay = torch.zeros((E,), dtype=bd, device=self.device)
            self.sw_nmda_rise = torch.zeros((E,), dtype=bd, device=self.device)

        self._queue: List[DelayedReleaseEvent] = []
        self.last_arrived_events: List[DelayedReleaseEvent] = []
        self.t_ms: float = 0.0

    def set_weights(self, weights: torch.Tensor) -> None:
        w = weights.to(device=self.device, dtype=self.dtype)
        if torch.any(w < 0.0):
            raise ValueError("Synaptic weights must be >= 0 (Decision 2)")
        self.w = w.clone()

    def decay_stp_to(self, t_ms: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Analytically decay STP states (u, x) to timestamp t_ms without mutating weights."""
        dt_vec = torch.clamp(
            torch.full_like(self.last_stp_t_ms, float(t_ms)) - self.last_stp_t_ms,
            min=0.0,
        )
        U = self.cfg.u_baseline
        if self.cfg.facilitation_enabled:
            exp_f = torch.exp(-dt_vec / self.cfg.tau_f_ms)
            self.u = U + (self.u - U) * exp_f
        else:
            self.u = torch.full_like(self.u, U)
        exp_d = torch.exp(-dt_vec / self.cfg.tau_d_ms)
        self.x = 1.0 - (1.0 - self.x) * exp_d
        self.last_stp_t_ms = torch.full_like(self.last_stp_t_ms, float(t_ms))
        return self.u.clone(), self.x.clone()

    def on_presynaptic_spike(self, edge_idx: int, t_spike_ms: float) -> float:
        """Execute presynaptic release at t_emit = t_spike_ms, capture w_e, and enqueue arrival at t_emit + delay_ms."""
        dt_e = max(0.0, float(t_spike_ms) - float(self.last_stp_t_ms[edge_idx].item()))
        U = self.cfg.u_baseline
        if self.cfg.facilitation_enabled:
            u_val = U + (float(self.u[edge_idx].item()) - U) * math.exp(-dt_e / self.cfg.tau_f_ms)
            u_plus = min(1.0, max(0.0, u_val + U * (1.0 - u_val)))
        else:
            u_plus = U
        x_val = 1.0 - (1.0 - float(self.x[edge_idx].item())) * math.exp(-dt_e / self.cfg.tau_d_ms)
        q = u_plus * x_val
        x_plus = min(1.0, max(0.0, x_val - q))

        self.u[edge_idx] = u_plus
        self.x[edge_idx] = x_plus
        self.last_stp_t_ms[edge_idx] = float(t_spike_ms)

        w_cap = float(self.w[edge_idx].item())
        self._queue.append(
            DelayedReleaseEvent(
                t_arrival_ms=float(t_spike_ms) + self.cfg.delay_ms,
                edge_idx=int(edge_idx),
                q_release=q,
                w_captured=w_cap,
                t_emit_ms=float(t_spike_ms),
            )
        )
        return q

    @property
    def s(self) -> torch.Tensor:
        if self.cfg.tau_rise_ms > 0.0:
            return self._biexp_norm * (self.s_decay - self.s_rise)
        return self.s_decay

    @property
    def conductance_nS(self) -> torch.Tensor:
        if self.cfg.tau_rise_ms > 0.0:
            sw = self._biexp_norm * (self.sw_decay - self.sw_rise)
        else:
            sw = self.sw_decay
        g = self.cfg.g_bar_nS * sw
        if g.dtype != self.dtype:
            # Mixed precision: promote the float32 buffer conductance to the float64 state dtype.
            g = g.to(self.dtype)
        return g

    @property
    def conductance_nmda_nS(self) -> torch.Tensor:
        if not self._has_nmda:
            return torch.zeros((self.num_synapses,), dtype=self.dtype, device=self.device)
        if self.cfg.tau_rise_nmda_ms > 0.0:
            sw = self._biexp_norm_nmda * (self.sw_nmda_decay - self.sw_nmda_rise)
        else:
            sw = self.sw_nmda_decay
        g = self.cfg.g_bar_nmda_nS * sw
        if g.dtype != self.dtype:
            g = g.to(self.dtype)
        return g

    def step(
        self,
        dt_ms: Optional[float] = None,
        pre_spikes: Optional[torch.Tensor] = None,
        pre_spike_times_ms: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advance synapse by dt_ms, processing presynaptic releases and delayed arrivals.

        Populates `self.last_arrived_events` with all DelayedReleaseEvent objects whose
        t_arrival_ms fell in (t_ms, t_ms + dt_ms], sorted deterministically by
        (t_arrival_ms, edge_idx), so downstream plasticity modules consume the exact
        single-delayed arrival timestamps.

        Returns effective receptor conductance g_{e,r}(t) [E] in nS.
        """
        dt = float(self.solver.dt_ms if dt_ms is None else dt_ms)
        if self.cfg.delay_ms < dt - 1e-12:
            raise ValueError(f"Minimum delay rule violated: delay_ms ({self.cfg.delay_ms}) < dt_ms ({dt})")
        t_next = self.t_ms + dt
        self.last_arrived_events = []

        # 1. Process new presynaptic spikes (release + weight capture + delayed enqueue)
        if pre_spikes is not None:
            sp_cpu = pre_spikes.detach().to("cpu", dtype=torch.bool)
            for e in range(self.num_synapses):
                if bool(sp_cpu[e].item()):
                    t_sp = t_next if pre_spike_times_ms is None else float(pre_spike_times_ms[e].item())
                    if math.isnan(t_sp):
                        t_sp = t_next
                    self.on_presynaptic_spike(e, t_sp)

        # 2. Exact exponential decay of existing receptor states across dt
        exp_d = math.exp(-dt / self.cfg.tau_decay_ms)
        self.s_decay = self.s_decay * exp_d
        self.sw_decay = self.sw_decay * exp_d
        if self.cfg.tau_rise_ms > 0.0:
            exp_r = math.exp(-dt / self.cfg.tau_rise_ms)
            self.s_rise = self.s_rise * exp_r
            self.sw_rise = self.sw_rise * exp_r
        if self._has_nmda:
            exp_dn = math.exp(-dt / self.cfg.tau_decay_nmda_ms)
            self.sw_nmda_decay = self.sw_nmda_decay * exp_dn
            if self.cfg.tau_rise_nmda_ms > 0.0:
                exp_rn = math.exp(-dt / self.cfg.tau_rise_nmda_ms)
                self.sw_nmda_rise = self.sw_nmda_rise * exp_rn

        # 3. Deterministic arrival of delayed release events in (t_ms, t_next]
        if self._queue:
            due = [ev for ev in self._queue if ev.t_arrival_ms <= t_next + 1e-12]
            if due:
                self._queue = [ev for ev in self._queue if ev.t_arrival_ms > t_next + 1e-12]
                due.sort(key=lambda ev: (ev.t_arrival_ms, ev.edge_idx))
                self.last_arrived_events = list(due)
                for ev in due:
                    rem = max(0.0, t_next - ev.t_arrival_ms)
                    fd = math.exp(-rem / self.cfg.tau_decay_ms)
                    dq = ev.q_release * fd
                    dqw = ev.q_release * ev.w_captured * fd
                    self.s_decay[ev.edge_idx] = self.s_decay[ev.edge_idx] + dq
                    self.sw_decay[ev.edge_idx] = self.sw_decay[ev.edge_idx] + dqw
                    if self.cfg.tau_rise_ms > 0.0:
                        fr = math.exp(-rem / self.cfg.tau_rise_ms)
                        self.s_rise[ev.edge_idx] = self.s_rise[ev.edge_idx] + ev.q_release * fr
                        self.sw_rise[ev.edge_idx] = self.sw_rise[ev.edge_idx] + ev.q_release * ev.w_captured * fr
                    if self._has_nmda:
                        fd_n = math.exp(-rem / self.cfg.tau_decay_nmda_ms)
                        self.sw_nmda_decay[ev.edge_idx] = self.sw_nmda_decay[ev.edge_idx] + ev.q_release * ev.w_captured * fd_n
                        if self.cfg.tau_rise_nmda_ms > 0.0:
                            fr_n = math.exp(-rem / self.cfg.tau_rise_nmda_ms)
                            self.sw_nmda_rise[ev.edge_idx] = self.sw_nmda_rise[ev.edge_idx] + ev.q_release * ev.w_captured * fr_n

        self.t_ms = t_next
        return self.conductance_nS.clone()
