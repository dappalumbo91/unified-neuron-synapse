"""v0.8.0 Phase 3 — Continual Learning & Consolidation Mechanisms.

Four independently switchable, composable continual-learning hooks for
IntegratedLearningNetwork, all maintaining master weights and consolidation
state in verified float64:

1. FastSlowWeightsHook (M1): dual-timescale fast/slow synaptic weights with
   bounded effective weight and periodic / task-boundary consolidation.
2. ImportanceProtectionHook (M2): online diagonal synaptic importance
   (path-integral / SI-style) scaling down updates on Task-1-critical synapses.
3. ContextGatedSubpopulationHook (M3): multi-column pathway gating driven by
   explicit task context_id (with transparent parameter/edge accounting and
   context-free fallback support).
4. BudgetedReplayHook (M4): bounded episodic replay buffer with explicit
   buffer-size and replay-trial budget accounting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from ..network.integrated_core import IntegratedLearningNetwork, TrialResult


@dataclass(frozen=True)
class ConsolidationHookConfig:
    """Phase 3 continual-learning extension hook configuration."""

    enabled: bool = False
    fast_slow_weights: bool = False
    importance_protection: bool = False
    context_gated_subpopulations: bool = False
    budgeted_replay: bool = False
    consolidation_interval_trials: int = 0
    # Mechanism 1: Fast / slow synaptic weights
    fast_slow_consolidate_rate: float = 0.50
    fast_slow_boundary_decay: float = 0.0
    fast_slow_lr_scale: float = 1.0
    fast_slow_w_fast_max: float = 1.50
    # Mechanism 2: Importance-protected plasticity
    importance_protection_strength: float = 0.70
    importance_damping: float = 0.50
    # Mechanism 3: Context-gated sub-populations
    inactive_plasticity_gain: float = 0.0
    # Mechanism 4: Budget-accounted replay
    replay_buffer_capacity: int = 16
    replay_every_n_trials: int = 2
    replay_batch_size: int = 1


class ConsolidationHook:
    """Phase 3 continual-learning extension point (no-op default when disabled)."""

    def on_network_init(self, network: "IntegratedLearningNetwork") -> None:
        return None

    def resolve_readout_name(self, context_id: Optional[str], default_name: str) -> str:
        return default_name

    def filter_weight_update(
        self,
        edge_idx: int,
        w_old: float,
        dw: float,
        context_id: Optional[str] = None,
    ) -> float:
        return dw

    def on_trial_end(
        self,
        network: "IntegratedLearningNetwork",
        trial_result: "TrialResult",
        context_id: Optional[str] = None,
    ) -> None:
        return None

    def on_task_boundary(self, network: "IntegratedLearningNetwork", task_id: str) -> None:
        return None

    def consolidation_state_params(self) -> int:
        return 0

    def budget_summary(self) -> Dict[str, Any]:
        return {
            "mechanism": "none",
            "extra_state_params": 0,
            "extra_replay_trials": 0,
            "uses_context_signal": False,
        }


# ---------------------------------------------------------------------------
# Mechanism 1: Fast / Slow Synaptic Weight Consolidation
# ---------------------------------------------------------------------------


class FastSlowWeightsHook(ConsolidationHook):
    """Dual-timescale synaptic weights (w_eff = clip(w_slow + w_fast, w_min, w_max)) in float64."""

    def __init__(
        self,
        *,
        consolidate_rate: float = 0.50,
        boundary_fast_decay: float = 0.0,
        fast_lr_scale: float = 1.0,
        w_fast_max: float = 1.50,
        consolidation_interval_trials: int = 0,
    ) -> None:
        if not (0.0 <= consolidate_rate <= 1.0):
            raise ValueError("consolidate_rate must be in [0, 1]")
        if not (0.0 <= boundary_fast_decay <= 1.0):
            raise ValueError("boundary_fast_decay must be in [0, 1]")
        if fast_lr_scale <= 0.0:
            raise ValueError("fast_lr_scale must be > 0")
        if w_fast_max <= 0.0:
            raise ValueError("w_fast_max must be > 0")
        self.consolidate_rate = float(consolidate_rate)
        self.boundary_fast_decay = float(boundary_fast_decay)
        self.fast_lr_scale = float(fast_lr_scale)
        self.w_fast_max = float(w_fast_max)
        self.consolidation_interval_trials = int(consolidation_interval_trials)

        self.w_slow: Dict[int, float] = {}
        self.w_fast: Dict[int, float] = {}
        self.w_min: float = 0.05
        self.w_max: float = 2.0
        self.learning_trials: int = 0
        self.consolidation_events: int = 0

    def on_network_init(self, network: "IntegratedLearningNetwork") -> None:
        self.w_min = float(network.config.plasticity.w_min)
        self.w_max = float(network.config.plasticity.w_max)
        self.w_slow.clear()
        self.w_fast.clear()
        for ei, plast in enumerate(network.net.plasticity):
            if plast is not None:
                self.w_slow[ei] = float(network.net.synapses[ei].w.item())
                self.w_fast[ei] = 0.0
        self.learning_trials = 0
        self.consolidation_events = 0

    def filter_weight_update(
        self,
        edge_idx: int,
        w_old: float,
        dw: float,
        context_id: Optional[str] = None,
    ) -> float:
        if edge_idx not in self.w_slow:
            return dw
        dw_fast = self.fast_lr_scale * float(dw)
        wf_new = max(-self.w_fast_max, min(self.w_fast_max, self.w_fast[edge_idx] + dw_fast))
        w_eff_new = max(self.w_min, min(self.w_max, self.w_slow[edge_idx] + wf_new))
        # Preserve exact float64 invariant: w_slow + w_fast == w_eff
        self.w_fast[edge_idx] = w_eff_new - self.w_slow[edge_idx]
        return w_eff_new - float(w_old)

    def consolidate(self, network: "IntegratedLearningNetwork", *, is_boundary: bool) -> None:
        td = network.net.dtype
        dev = network.net.device
        for ei in list(self.w_slow.keys()):
            transfer = self.consolidate_rate * self.w_fast[ei]
            ws_new = max(self.w_min, min(self.w_max, self.w_slow[ei] + transfer))
            decay = self.boundary_fast_decay if is_boundary else (1.0 - self.consolidate_rate)
            wf_new = max(-self.w_fast_max, min(self.w_fast_max, self.w_fast[ei] * decay))
            w_eff = max(self.w_min, min(self.w_max, ws_new + wf_new))
            self.w_slow[ei] = ws_new
            self.w_fast[ei] = w_eff - ws_new
            network.net.synapses[ei].set_weights(torch.tensor([w_eff], dtype=td, device=dev))
        self.consolidation_events += 1

    def on_trial_end(
        self,
        network: "IntegratedLearningNetwork",
        trial_result: "TrialResult",
        context_id: Optional[str] = None,
    ) -> None:
        if getattr(network, "_last_trial_learn", False):
            self.learning_trials += 1
            if (
                self.consolidation_interval_trials > 0
                and self.learning_trials % self.consolidation_interval_trials == 0
            ):
                self.consolidate(network, is_boundary=False)

    def on_task_boundary(self, network: "IntegratedLearningNetwork", task_id: str) -> None:
        self.consolidate(network, is_boundary=True)

    def consolidation_state_params(self) -> int:
        # One float64 slow-weight state per plastic synapse (w_fast is derived from w_eff - w_slow)
        return len(self.w_slow)

    def budget_summary(self) -> Dict[str, Any]:
        return {
            "mechanism": "fast_slow_weights",
            "consolidate_rate": self.consolidate_rate,
            "boundary_fast_decay": self.boundary_fast_decay,
            "fast_lr_scale": self.fast_lr_scale,
            "w_fast_max": self.w_fast_max,
            "consolidation_interval_trials": self.consolidation_interval_trials,
            "consolidation_events": self.consolidation_events,
            "extra_state_params": self.consolidation_state_params(),
            "extra_replay_trials": 0,
            "uses_context_signal": False,
        }


# ---------------------------------------------------------------------------
# Mechanism 2: Importance-Protected Plasticity
# ---------------------------------------------------------------------------


class ImportanceProtectionHook(ConsolidationHook):
    """Online diagonal synaptic importance scaling down updates on consolidated synapses."""

    def __init__(
        self,
        *,
        protection_strength: float = 0.70,
        importance_damping: float = 0.50,
    ) -> None:
        if not (0.0 <= protection_strength <= 1.0):
            raise ValueError("protection_strength must be in [0, 1]")
        if importance_damping <= 0.0:
            raise ValueError("importance_damping must be > 0")
        self.protection_strength = float(protection_strength)
        self.importance_damping = float(importance_damping)

        self.omega_running: Dict[int, float] = {}
        self.omega_consolidated: Dict[int, float] = {}
        self.importance: Dict[int, float] = {}
        self.boundaries_seen: int = 0

    def on_network_init(self, network: "IntegratedLearningNetwork") -> None:
        self.omega_running.clear()
        self.omega_consolidated.clear()
        self.importance.clear()
        for ei, plast in enumerate(network.net.plasticity):
            if plast is not None:
                self.omega_running[ei] = 0.0
                self.omega_consolidated[ei] = 0.0
                self.importance[ei] = 0.0
        self.boundaries_seen = 0

    def filter_weight_update(
        self,
        edge_idx: int,
        w_old: float,
        dw: float,
        context_id: Optional[str] = None,
    ) -> float:
        if edge_idx not in self.importance:
            return dw
        imp = self.importance[edge_idx]
        scale = 1.0 - self.protection_strength * imp
        dw_eff = float(dw) * scale
        # Accumulate path-integral importance for the current task
        self.omega_running[edge_idx] += abs(dw_eff)
        return dw_eff

    def on_task_boundary(self, network: "IntegratedLearningNetwork", task_id: str) -> None:
        for ei in self.omega_running:
            self.omega_consolidated[ei] += self.omega_running[ei]
            self.omega_running[ei] = 0.0
            oc = self.omega_consolidated[ei]
            self.importance[ei] = oc / (oc + self.importance_damping)
        self.boundaries_seen += 1

    def consolidation_state_params(self) -> int:
        # One consolidated float64 importance scalar per plastic synapse
        return len(self.importance)

    def budget_summary(self) -> Dict[str, Any]:
        mean_imp = float(np.mean(list(self.importance.values()))) if self.importance else 0.0
        max_imp = float(np.max(list(self.importance.values()))) if self.importance else 0.0
        return {
            "mechanism": "importance_protection",
            "protection_strength": self.protection_strength,
            "importance_damping": self.importance_damping,
            "boundaries_seen": self.boundaries_seen,
            "mean_importance": mean_imp,
            "max_importance": max_imp,
            "extra_state_params": self.consolidation_state_params(),
            "extra_replay_trials": 0,
            "uses_context_signal": False,
        }


# ---------------------------------------------------------------------------
# Mechanism 3: Context-Gated Sub-populations / Pathways
# ---------------------------------------------------------------------------


class ContextGatedSubpopulationHook(ConsolidationHook):
    """Routes each task context_id to a designated column sub-population and readout.

    Plasticity updates on inactive columns are scaled by inactive_plasticity_gain
    (default 0.0, isolating earlier task pathways). Requires explicit context_id
    at training and evaluation time for task-incremental routing; falls back to
    default_readout_name when context_id is None.
    """

    def __init__(
        self,
        *,
        inactive_plasticity_gain: float = 0.0,
        context_to_column: Optional[Dict[str, int]] = None,
        layer_index: int = 0,
    ) -> None:
        if not (0.0 <= inactive_plasticity_gain <= 1.0):
            raise ValueError("inactive_plasticity_gain must be in [0, 1]")
        self.inactive_plasticity_gain = float(inactive_plasticity_gain)
        self.layer_index = int(layer_index)
        self._explicit_map: Dict[str, int] = dict(context_to_column) if context_to_column else {}
        self.context_to_column: Dict[str, int] = dict(self._explicit_map)
        self.num_columns: int = 1
        self.edge_to_column: Dict[int, int] = {}
        self.column_readout_names: Dict[int, str] = {}

    def on_network_init(self, network: "IntegratedLearningNetwork") -> None:
        self.context_to_column = dict(self._explicit_map)
        self.num_columns = network.config.layers[self.layer_index].num_columns
        self.edge_to_column.clear()
        self.column_readout_names.clear()

        # Map each neuron id in target layer to its column index
        nid_to_col: Dict[int, int] = {}
        for (li, ci), nids in network.column_neuron_ids.items():
            if li == self.layer_index:
                for nid in nids:
                    nid_to_col[nid] = ci

        for ei, edge in enumerate(network.net.edges):
            if edge.post_id in nid_to_col:
                self.edge_to_column[ei] = nid_to_col[edge.post_id]

        # Discover per-column readout heads
        for rname, head in network.readouts.items():
            if head.cfg.source_layer == self.layer_index and len(head.cfg.source_columns) == 1:
                col_idx = head.cfg.source_columns[0]
                self.column_readout_names.setdefault(col_idx, rname)

    def _get_or_assign_column(self, context_id: Optional[str]) -> Optional[int]:
        if context_id is None:
            return None
        if context_id not in self.context_to_column:
            assigned = len(self.context_to_column) % max(1, self.num_columns)
            self.context_to_column[context_id] = assigned
        return self.context_to_column[context_id]

    def resolve_readout_name(self, context_id: Optional[str], default_name: str) -> str:
        col = self._get_or_assign_column(context_id)
        if col is not None and col in self.column_readout_names:
            return self.column_readout_names[col]
        return default_name

    def filter_weight_update(
        self,
        edge_idx: int,
        w_old: float,
        dw: float,
        context_id: Optional[str] = None,
    ) -> float:
        col = self._get_or_assign_column(context_id)
        if col is None or edge_idx not in self.edge_to_column:
            return dw
        if self.edge_to_column[edge_idx] == col:
            return dw
        return float(dw) * self.inactive_plasticity_gain

    def on_task_boundary(self, network: "IntegratedLearningNetwork", task_id: str) -> None:
        self._get_or_assign_column(task_id)

    def consolidation_state_params(self) -> int:
        # Context-to-column routing entries (tiny discrete map)
        return len(self.context_to_column)

    def budget_summary(self) -> Dict[str, Any]:
        return {
            "mechanism": "context_gated_subpopulations",
            "num_columns": self.num_columns,
            "inactive_plasticity_gain": self.inactive_plasticity_gain,
            "context_to_column": dict(self.context_to_column),
            "extra_state_params": self.consolidation_state_params(),
            "extra_replay_trials": 0,
            "uses_context_signal": True,
            "context_signal_description": "Discrete task context_id routes active column readout and gates inactive-column plasticity",
        }


# ---------------------------------------------------------------------------
# Mechanism 4: Budget-Accounted Replay / Rehearsal
# ---------------------------------------------------------------------------


@dataclass
class ReplaySample:
    spike_train: np.ndarray
    target_y: int
    context_id: Optional[str]


class BudgetedReplayHook(ConsolidationHook):
    """Bounded episodic replay buffer with explicit budget accounting."""

    def __init__(
        self,
        *,
        buffer_capacity: int = 16,
        replay_every_n_trials: int = 2,
        replay_batch_size: int = 1,
        seed: int = 101,
    ) -> None:
        if buffer_capacity < 2:
            raise ValueError("buffer_capacity must be >= 2")
        if replay_every_n_trials < 1:
            raise ValueError("replay_every_n_trials must be >= 1")
        if replay_batch_size < 1:
            raise ValueError("replay_batch_size must be >= 1")
        self.buffer_capacity = int(buffer_capacity)
        self.replay_every_n_trials = int(replay_every_n_trials)
        self.replay_batch_size = int(replay_batch_size)
        self.seed = int(seed)

        self._rng = np.random.default_rng(self.seed)
        self._current_task_samples: List[ReplaySample] = []
        self._replay_archive: List[ReplaySample] = []
        self._in_replay: bool = False
        self._new_task_trials: int = 0
        self.replay_trials_executed: int = 0

    def on_network_init(self, network: "IntegratedLearningNetwork") -> None:
        self._rng = np.random.default_rng(self.seed)
        self._current_task_samples.clear()
        self._replay_archive.clear()
        self._in_replay = False
        self._new_task_trials = 0
        self.replay_trials_executed = 0

    def on_trial_end(
        self,
        network: "IntegratedLearningNetwork",
        trial_result: "TrialResult",
        context_id: Optional[str] = None,
    ) -> None:
        if self._in_replay:
            return
        if not getattr(network, "_last_trial_learn", False):
            return
        sp = getattr(network, "_last_trial_spike_train", None)
        y = getattr(network, "_last_trial_target_y", None)
        if sp is None or y is None:
            return

        # Record sample from the current task for potential archiving at task boundary
        self._current_task_samples.append(
            ReplaySample(spike_train=np.array(sp, copy=True), target_y=int(y), context_id=context_id)
        )

        # Interleave budgeted replay from earlier tasks if archive is non-empty
        if self._replay_archive:
            self._new_task_trials += 1
            if self._new_task_trials % self.replay_every_n_trials == 0:
                self._in_replay = True
                try:
                    for _ in range(self.replay_batch_size):
                        idx = int(self._rng.integers(0, len(self._replay_archive)))
                        sample = self._replay_archive[idx]
                        network.run_trial(
                            sample.spike_train,
                            target_y=sample.target_y,
                            learn=True,
                            context_id=sample.context_id,
                        )
                        self.replay_trials_executed += 1
                finally:
                    self._in_replay = False

    def on_task_boundary(self, network: "IntegratedLearningNetwork", task_id: str) -> None:
        if not self._current_task_samples:
            return
        # Stratified selection across labels to keep the bounded buffer class-balanced
        by_class: Dict[int, List[ReplaySample]] = {}
        for s in self._current_task_samples:
            by_class.setdefault(s.target_y, []).append(s)

        combined = list(self._replay_archive)
        selected: List[ReplaySample] = []
        classes = sorted(by_class.keys())
        per_class = max(1, self.buffer_capacity // max(1, len(classes)))
        for c in classes:
            pool = by_class[c]
            k = min(len(pool), per_class)
            idxs = self._rng.choice(len(pool), size=k, replace=False)
            selected.extend(pool[int(i)] for i in idxs)

        combined.extend(selected)
        if len(combined) > self.buffer_capacity:
            idxs = self._rng.choice(len(combined), size=self.buffer_capacity, replace=False)
            combined = [combined[int(i)] for i in sorted(idxs)]

        self._replay_archive = combined
        self._current_task_samples.clear()
        self._new_task_trials = 0

    def consolidation_state_params(self) -> int:
        # Stored replay trials are accounted separately in budget_summary (not synaptic weights)
        return 0

    def budget_summary(self) -> Dict[str, Any]:
        return {
            "mechanism": "budgeted_replay",
            "buffer_capacity": self.buffer_capacity,
            "stored_replay_trials": len(self._replay_archive),
            "replay_every_n_trials": self.replay_every_n_trials,
            "replay_batch_size": self.replay_batch_size,
            "extra_replay_trials": self.replay_trials_executed,
            "extra_state_params": 0,
            "uses_context_signal": False,
        }


# ---------------------------------------------------------------------------
# Composable Hook & Config Builder
# ---------------------------------------------------------------------------


class CompositeConsolidationHook(ConsolidationHook):
    """Composes multiple ConsolidationHook mechanisms in deterministic order."""

    def __init__(self, hooks: Sequence[ConsolidationHook]) -> None:
        self.hooks: Tuple[ConsolidationHook, ...] = tuple(hooks)

    def on_network_init(self, network: "IntegratedLearningNetwork") -> None:
        for h in self.hooks:
            h.on_network_init(network)

    def resolve_readout_name(self, context_id: Optional[str], default_name: str) -> str:
        name = default_name
        for h in self.hooks:
            name = h.resolve_readout_name(context_id, name)
        return name

    def filter_weight_update(
        self,
        edge_idx: int,
        w_old: float,
        dw: float,
        context_id: Optional[str] = None,
    ) -> float:
        cur_dw = dw
        for h in self.hooks:
            cur_dw = h.filter_weight_update(edge_idx, w_old, cur_dw, context_id=context_id)
        return cur_dw

    def on_trial_end(
        self,
        network: "IntegratedLearningNetwork",
        trial_result: "TrialResult",
        context_id: Optional[str] = None,
    ) -> None:
        for h in self.hooks:
            h.on_trial_end(network, trial_result, context_id=context_id)

    def on_task_boundary(self, network: "IntegratedLearningNetwork", task_id: str) -> None:
        for h in self.hooks:
            h.on_task_boundary(network, task_id)

    def consolidation_state_params(self) -> int:
        return sum(h.consolidation_state_params() for h in self.hooks)

    def budget_summary(self) -> Dict[str, Any]:
        sub = [h.budget_summary() for h in self.hooks]
        return {
            "mechanism": "composite",
            "active_mechanisms": [s.get("mechanism", "unknown") for s in sub],
            "extra_state_params": self.consolidation_state_params(),
            "extra_replay_trials": sum(int(s.get("extra_replay_trials", 0)) for s in sub),
            "uses_context_signal": any(bool(s.get("uses_context_signal", False)) for s in sub),
            "sub_hooks": sub,
        }


def build_consolidation_hook(
    cfg: ConsolidationHookConfig,
    *,
    seed: int = 101,
) -> ConsolidationHook:
    """Instantiate the configured Phase 3 consolidation hook(s) from ConsolidationHookConfig."""
    if not cfg.enabled:
        return ConsolidationHook()

    hooks: List[ConsolidationHook] = []
    # Order: Context gating -> Importance scaling -> Fast/Slow dual weights -> Budgeted replay
    if cfg.context_gated_subpopulations:
        hooks.append(
            ContextGatedSubpopulationHook(
                inactive_plasticity_gain=cfg.inactive_plasticity_gain,
            )
        )
    if cfg.importance_protection:
        hooks.append(
            ImportanceProtectionHook(
                protection_strength=cfg.importance_protection_strength,
                importance_damping=cfg.importance_damping,
            )
        )
    if cfg.fast_slow_weights:
        hooks.append(
            FastSlowWeightsHook(
                consolidate_rate=cfg.fast_slow_consolidate_rate,
                boundary_fast_decay=cfg.fast_slow_boundary_decay,
                fast_lr_scale=cfg.fast_slow_lr_scale,
                w_fast_max=cfg.fast_slow_w_fast_max,
                consolidation_interval_trials=cfg.consolidation_interval_trials,
            )
        )
    if cfg.budgeted_replay:
        hooks.append(
            BudgetedReplayHook(
                buffer_capacity=cfg.replay_buffer_capacity,
                replay_every_n_trials=cfg.replay_every_n_trials,
                replay_batch_size=cfg.replay_batch_size,
                seed=seed,
            )
        )

    if not hooks:
        return ConsolidationHook()
    if len(hooks) == 1:
        return hooks[0]
    return CompositeConsolidationHook(hooks)

