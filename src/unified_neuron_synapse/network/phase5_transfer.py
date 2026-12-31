"""v0.8.0 Phase 5 (Track A): Transferable learning, routing, readouts, and context inference.

Opt-in experimental module built on top of IntegratedLearningNetwork without altering
any v0.7.2 defaults or core Cap 3-5 behavior.

Implements Decisions Q1-Q9 (Sections 13A and 13B of V0_8_0_PHASE5_SCALE_OUT_DESIGN.md)
and the frozen protocol in docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md.
"""
from __future__ import annotations

import math
import time
import dataclasses
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch

from unified_neuron_synapse.config import SpikeMode
from unified_neuron_synapse.synapse.profiles import get_synapse_profile
import torch.nn as nn

from unified_neuron_synapse.network.integrated_core import (
    AdaptationMechanismConfig,
    CoordinationMechanismConfig,
    IntegratedLearningNetwork,
    IntegratedNetworkConfig,
    LayerConfig,
    PlasticityMechanismConfig,
    ReadoutHeadConfig,
    RoutingConnectionConfig,
    UnitMechanismConfig,
)
from unified_neuron_synapse.config import SolverConfig
from unified_neuron_synapse.precision import PrecisionPolicy, PrecisionPolicyError

RoutingMode = Literal["fixed_modulo", "fixed_one_per_dendrite", "randomized", "learned"]
Phase5ReadoutMode = Literal[
    "H0_spike_count",
    "H1_branch_tiebreak",
    "H3_shared_linear",
    "H3_branch_concat",
    "H3_branch_specific",
]
TemporalFeatureMode = Literal[
    "peak_only",
    "time_to_peak",
    "duration_m55",
    "integrated",
    "two_window_dend",
    "two_window_plus_tpeak",
    "four_window_dend",
]
ContextSignatureMode = Literal["default", "pair_focused"]
RoutingGradMode = Literal[
    "default",
    "input_dependent",
    "competitive_wta",
    "corr_hebbian",
    "combined",
]
TaskPairId = Literal[
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
    "P3_Hard_TemporalOrder",
    "P3H_Dev_L1",
    "P3H_Dev_L2",
    "P3H_Dev_L3",
]

DT_MS = 0.5
DURATION_MS = 80.0
NUM_STEPS = int(round(DURATION_MS / DT_MS))  # 160
NUM_CHANNELS = 4
RoutingConsolidationMode = Literal["none", "stc_tag_capture"]
WeightConsolidationMode = Literal["none", "stc_fast_slow", "stc_ctx_fast_slow"]
CHECKPOINTS = (0, 20, 40, 60)
LADDER_CHECKPOINTS: Tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12, 20, 30, 40, 60)
LADDER_BUDGETS: Dict[str, Tuple[int, int, int]] = {
    "very_limited": (2, 4, 6),
    "limited": (4, 8, 12),
    "moderate": (10, 20, 30),
    "full": (20, 40, 60),
}


@dataclass(frozen=True)
class SeedBundle:
    """Explicitly separated provenance seeds (Section 13A.1)."""

    sweep_seed: int
    model_init_seed: int
    data_gen_seed: int
    env_seed: int

    @classmethod
    def from_sweep_seed(cls, s: int) -> "SeedBundle":
        return cls(
            sweep_seed=int(s),
            model_init_seed=int(s),
            data_gen_seed=int(s) + 10000,
            env_seed=int(s) + 20000,
        )

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class TrialExample:
    spikes: np.ndarray  # shape (T, 4), float64 0/1
    label: int  # 0 or 1
    context_id: int  # 0 for Task A, 1 for Task B
    task_name: str


def _poisson_burst(
    rng: np.random.Generator,
    T: int,
    dt_ms: float,
    active_channels: Sequence[int],
    win_start_ms: float,
    win_end_ms: float,
    active_rate_hz: float,
    bg_rate_hz: float,
    jitter_ms: float = 0.0,
) -> np.ndarray:
    """Generate a 4-channel Poisson spike train with optional spike-time jitter."""
    dt_s = dt_ms / 1000.0
    spikes = np.zeros((T, NUM_CHANNELS), dtype=np.float64)
    p_bg = min(0.95, bg_rate_hz * dt_s)
    p_act = min(0.95, active_rate_hz * dt_s)
    s0 = max(0, int(round(win_start_ms / dt_ms)))
    s1 = min(T, int(round(win_end_ms / dt_ms)))

    bg_mask = rng.random((T, NUM_CHANNELS)) < p_bg
    spikes[bg_mask] = 1.0

    for ch in active_channels:
        act_mask = rng.random(s1 - s0) < p_act
        if jitter_ms > 0.0:
            idxs = np.nonzero(act_mask)[0] + s0
            if len(idxs) > 0:
                shifts = np.round(rng.normal(0.0, jitter_ms / dt_ms, size=len(idxs))).astype(int)
                shifted = np.clip(idxs + shifts, 0, T - 1)
                spikes[shifted, ch] = 1.0
        else:
            spikes[s0:s1, ch] = np.where(act_mask, 1.0, spikes[s0:s1, ch])
    return spikes


def _make_task_examples(
    task_name: str,
    context_id: int,
    n_examples: int,
    data_rng: np.random.Generator,
    env_rng: np.random.Generator,
) -> List[TrialExample]:
    """Generate balanced binary trials for a named Phase 5 task."""
    half = n_examples // 2
    labels = [0] * half + [1] * (n_examples - half)
    order = env_rng.permutation(len(labels))
    out: List[TrialExample] = []

    for idx in order:
        y = int(labels[idx])
        if task_name == "xor_pair_early":
            pair = (0, 1) if (y == 0 and data_rng.random() < 0.5) else (2, 3) if y == 0 else (
                (0, 2) if data_rng.random() < 0.5 else (1, 3)
            )
            sp = _poisson_burst(data_rng, NUM_STEPS, DT_MS, pair, 10.0, 40.0, 120.0, 5.0, 0.0)
        elif task_name == "xor_pair_delayed_noisy":
            pair = (0, 1) if (y == 0 and data_rng.random() < 0.5) else (2, 3) if y == 0 else (
                (0, 2) if data_rng.random() < 0.5 else (1, 3)
            )
            sp = _poisson_burst(data_rng, NUM_STEPS, DT_MS, pair, 35.0, 65.0, 120.0, 12.0, 2.0)
        elif task_name == "partial_t1":
            pair = (0, 1) if y == 0 else (2, 3)
            sp = _poisson_burst(data_rng, NUM_STEPS, DT_MS, pair, 10.0, 40.0, 120.0, 5.0, 0.0)
        elif task_name == "partial_t2":
            pair = (0, 2) if y == 0 else (1, 3)
            sp = _poisson_burst(data_rng, NUM_STEPS, DT_MS, pair, 10.0, 40.0, 120.0, 5.0, 0.0)
        elif task_name == "seq_order_pair01":
            first, second = ((0,), (1,)) if y == 0 else ((1,), (0,))
            sp1 = _poisson_burst(data_rng, NUM_STEPS, DT_MS, first, 10.0, 30.0, 120.0, 5.0, 0.0)
            sp2 = _poisson_burst(data_rng, NUM_STEPS, DT_MS, second, 35.0, 55.0, 120.0, 0.0, 0.0)
            sp = np.clip(sp1 + sp2, 0.0, 1.0)
        elif task_name == "seq_order_coupled_4ch":
            first, second = ((0, 2), (1, 3)) if y == 0 else ((1, 3), (0, 2))
            sp1 = _poisson_burst(data_rng, NUM_STEPS, DT_MS, first, 10.0, 30.0, 120.0, 5.0, 0.0)
            sp2 = _poisson_burst(data_rng, NUM_STEPS, DT_MS, second, 35.0, 55.0, 120.0, 0.0, 0.0)
            sp = np.clip(sp1 + sp2, 0.0, 1.0)
        elif task_name.startswith("seq_hard_"):
            parts = task_name.split("_")
            lvl = parts[2]
            is_b = (parts[3] == "b")
            params = {
                "l1": dict(t1a=(8.0, 24.0), t1b=(14.0, 30.0), dur=15.0, gap=(8.0, 16.0), bg=10.0, jit=1.5, n_dist=1, dist_hz=90.0, dist_dur=10.0),
                "l2": dict(t1a=(6.0, 28.0), t1b=(12.0, 32.0), dur=14.0, gap=(6.0, 18.0), bg=12.0, jit=2.0, n_dist=1, dist_hz=100.0, dist_dur=12.0),
                "l3": dict(t1a=(5.0, 30.0), t1b=(10.0, 34.0), dur=12.0, gap=(5.0, 16.0), bg=16.0, jit=2.5, n_dist=2, dist_hz=100.0, dist_dur=12.0),
            }[lvl]
            lo, hi = params["t1b"] if is_b else params["t1a"]
            t1 = float(data_rng.uniform(lo, hi))
            gap = float(data_rng.uniform(params["gap"][0], params["gap"][1]))
            dur = float(params["dur"])
            t2 = min(DURATION_MS - dur - 2.0, t1 + dur + gap)
            if is_b:
                first, second = ((0, 2), (1, 3)) if y == 0 else ((1, 3), (0, 2))
            else:
                first, second = ((0,), (1,)) if y == 0 else ((1,), (0,))
            sp1 = _poisson_burst(data_rng, NUM_STEPS, DT_MS, first, t1, t1 + dur, 120.0, params["bg"], params["jit"])
            sp2 = _poisson_burst(data_rng, NUM_STEPS, DT_MS, second, t2, t2 + dur, 120.0, 0.0, params["jit"])
            sp = sp1 + sp2
            for _ in range(int(params["n_dist"])):
                td = float(data_rng.uniform(6.0, DURATION_MS - params["dist_dur"] - 4.0))
                d_chs = (int(data_rng.choice([2, 3])),) if not is_b else (int(data_rng.choice([0, 1, 2, 3])),)
                sp_d = _poisson_burst(data_rng, NUM_STEPS, DT_MS, d_chs, td, td + params["dist_dur"], params["dist_hz"], 0.0, params["jit"])
                sp = sp + sp_d
            sp = np.clip(sp, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown Phase 5 task: {task_name}")
        out.append(TrialExample(spikes=sp, label=y, context_id=context_id, task_name=task_name))
    return out


def generate_pair_dataset(
    pair_id: TaskPairId,
    seeds: SeedBundle,
    n_train_a: int = 60,
    n_test_a: int = 40,
    n_train_b: int = 60,
    n_test_b: int = 40,
) -> Dict[str, Any]:
    """Generate deterministic train/test splits for a Phase 5 transfer pair."""
    pair_tasks: Dict[TaskPairId, Tuple[str, str]] = {
        "P1_NonlinearXOR_TemporalShift": ("xor_pair_early", "xor_pair_delayed_noisy"),
        "P2_Cap7_PartialConflict_Reuse": ("partial_t1", "partial_t2"),
        "P3_TemporalSequence_OrderTransfer": ("seq_order_pair01", "seq_order_coupled_4ch"),
        "P3_Hard_TemporalOrder": ("seq_hard_l2_a", "seq_hard_l2_b"),
        "P3H_Dev_L1": ("seq_hard_l1_a", "seq_hard_l1_b"),
        "P3H_Dev_L2": ("seq_hard_l2_a", "seq_hard_l2_b"),
        "P3H_Dev_L3": ("seq_hard_l3_a", "seq_hard_l3_b"),
    }
    task_a, task_b = pair_tasks[pair_id]
    data_rng_a_tr = np.random.default_rng(seeds.data_gen_seed * 17 + 1)
    data_rng_a_te = np.random.default_rng(seeds.data_gen_seed * 17 + 2)
    data_rng_b_tr = np.random.default_rng(seeds.data_gen_seed * 17 + 3)
    data_rng_b_te = np.random.default_rng(seeds.data_gen_seed * 17 + 4)

    env_rng_a_tr = np.random.default_rng(seeds.env_seed * 19 + 1)
    env_rng_a_te = np.random.default_rng(seeds.env_seed * 19 + 2)
    env_rng_b_tr = np.random.default_rng(seeds.env_seed * 19 + 3)
    env_rng_b_te = np.random.default_rng(seeds.env_seed * 19 + 4)

    train_a = _make_task_examples(task_a, 0, n_train_a, data_rng_a_tr, env_rng_a_tr)
    test_a = _make_task_examples(task_a, 0, n_test_a, data_rng_a_te, env_rng_a_te)
    train_b = _make_task_examples(task_b, 1, n_train_b, data_rng_b_tr, env_rng_b_tr)
    test_b = _make_task_examples(task_b, 1, n_test_b, data_rng_b_te, env_rng_b_te)

    # Unknown-context test set: perturbed/rate-shifted mixed inputs (no matching prototype)
    unk_rng = np.random.default_rng(seeds.data_gen_seed * 17 + 9)
    unknown_trials: List[TrialExample] = []
    for i in range(min(20, len(test_b))):
        base = test_b[i]
        noise = (unk_rng.random(base.spikes.shape) < (20.0 * DT_MS / 1000.0)).astype(np.float64)
        sp = np.clip(base.spikes + noise, 0.0, 1.0)
        unknown_trials.append(TrialExample(spikes=sp, label=base.label, context_id=-1, task_name="unknown"))

    # Context-transition stream: 10 A -> 10 B -> 10 A without external boundary labels
    n_tr = min(10, len(test_a) // 2, len(test_b))
    transition_trials = list(test_a[:n_tr]) + list(test_b[:n_tr]) + list(test_a[n_tr : 2 * n_tr])

    return {
        "pair_id": pair_id,
        "task_a": task_a,
        "task_b": task_b,
        "train_a": train_a,
        "test_a": test_a,
        "train_b": train_b,
        "test_b": test_b,
        "unknown_trials": unknown_trials,
        "transition_trials": transition_trials,
    }


@dataclass(frozen=True)
class Phase5Config:
    """Opt-in Phase 5 UAN candidate configuration."""

    name: str
    routing_mode: RoutingMode = "fixed_one_per_dendrite"
    readout_mode: Phase5ReadoutMode = "H3_branch_concat"
    num_dendrites: int = 4
    area_conserved: bool = True
    num_output_neurons: int = 2
    num_contexts: int = 2
    precision_mode: str = "cuda_float64"
    lr_readout: float = 0.05
    l2_readout: float = 1e-3
    lr_routing: float = 0.05
    routing_temp: float = 1.0
    eta_stdp: float = 0.05
    context_ema: float = 0.15
    # Opt-in remediation flags (defaults preserve original U0..U6 bit-identically)
    readout_center: bool = False
    readout_scale: bool = False
    readout_bias_l2: float = 0.0
    readout_ema_alpha: float = 0.1
    dendritic_mode: DendriticMode = "linear"
    temporal_feature_mode: TemporalFeatureMode = "peak_only"
    routing_init_std: float = 0.0
    routing_grad_mode: RoutingGradMode = "default"
    # Opt-in Phase 5C flags (defaults preserve Phase 5 bit-identically)
    routing_context_gating: bool = False
    routing_ctx_split: float = 0.5
    routing_consolidation_mode: RoutingConsolidationMode = "none"
    routing_cons_lambda: float = 0.08
    routing_cons_damp: float = 0.65
    # Opt-in Phase 5C.2 synaptic weight consolidation flags (defaults preserve Phase 5/5C bit-identically)
    weight_consolidation_mode: WeightConsolidationMode = "none"
    weight_cons_lambda: float = 0.0
    weight_cons_damp: float = 0.0
    weight_fast_split: float = 0.0
    weight_fast_decay: float = 0.0
    weight_fast_clip: float = 0.5
    # Opt-in Phase 5C.2 WP-B context inference flags (defaults preserve Phase 5/5C/5C.2 bit-identically)
    context_signature_mode: ContextSignatureMode = "default"
    context_infer_temp: float = 0.15
    context_entropy_gate: bool = False
    # Opt-in Phase 5C.3 WP-A kinetic dCaAP flags (all False = unchanged static gidon_dcaap)
    dcaap_use_m_kinetics: bool = False
    dcaap_tau_m_ms: float = 2.0
    dcaap_use_h_inactivation: bool = False
    dcaap_tau_h_inact_ms: float = 8.0
    dcaap_tau_h_rec_ms: float = 25.0
    dcaap_h_v_half_mV: float = -42.0
    dcaap_h_slope_mV: float = 4.0
    dcaap_use_repol_current: bool = False
    dcaap_g_repol_nS: float = 4.0
    dcaap_tau_r_ms: float = 10.0
    dcaap_e_repol_mV: float = -80.0
    dcaap_use_refractory: bool = False
    dcaap_tau_ref_ms: float = 20.0
    dcaap_ref_gain: float = 0.8
    # Opt-in Phase 5C.3 WP-B transfer-preserving consolidation refinements (defaults = exact Phase 5C.2 parity)
    weight_tag_sharpen_power: float = 1.0
    # Phase 5C.4 opt-in: shared synaptic knowledge base (only selectively tagged synapses use w_ctx residuals)
    weight_shared_knowledge_mode: bool = False
    # Phase 5C.4 opt-in: staged routing schedule (freeze routing for first N learning trials per task phase)
    routing_freeze_first_n_trials: int = 0
    weight_tag_quantile_floor: float = 0.0
    weight_ctx_full_plasticity: bool = False
    weight_cons_delay_trials: int = 0
    # Opt-in Phase 5C.7 AIS / NMDA / synapse-profile / fan-in prototype flags (default off = 6b7592b parity)
    ais_mode: SpikeMode = "adex"
    minimal_na_substeps: int = 10
    synapse_profile: str = "default"
    nmda_enabled: bool = False
    nmda_g_bar_nS: Optional[float] = None
    nmda_tau_rise_ms: float = 2.0
    nmda_tau_decay_ms: float = 60.0
    fan_in_per_channel: int = 1
    synapse_overrides: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Phase5Accounting:
    """Explicit accounting separating stored parameters from functional DoF."""

    synaptic_trainable_params: int
    readout_trainable_params: int
    routing_trainable_params: int
    stored_trainable_params: int
    functional_dof: int
    directed_edges: int
    compartments: int
    context_state_scalars: int
    extra_state_scalars: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


class Phase5TransferNetwork:
    """Opt-in Phase 5 UAN wrapper supporting routing variants, trained branch readouts,
    and distributed internal context state without modifying v0.7.2 defaults."""

    def __init__(self, config: Phase5Config, model_init_seed: int) -> None:
        self.cfg = config
        self.model_init_seed = int(model_init_seed)

        # Enforce precision policy: pure float32 online learning is forbidden (Q9)
        self.policy = PrecisionPolicy(mode=config.precision_mode)
        if self.policy.mode == "float32_inference_only":
            raise PrecisionPolicyError("Pure float32 online learning is prohibited in Phase 5 (Decision Q9).")
        if self.policy.mode == "cuda_float64" and not torch.cuda.is_available():
            raise RuntimeError("cuda_float64 requested but CUDA is not available.")

        self.rng = np.random.default_rng(self.model_init_seed)
        self.K = int(config.num_dendrites)
        self.num_out = int(config.num_output_neurons)
        self.num_contexts = int(config.num_contexts)

        # Build underlying IntegratedLearningNetwork with K dendrites (area-conserved if enabled)
        scale = (2.0 / self.K) if (config.area_conserved and self.K > 2) else 1.0
        out_unit = UnitMechanismConfig(
            num_dendrites=self.K,
            dendritic_mode=config.dendritic_mode,
            spike_mode=config.ais_mode,
            minimal_na_substeps=config.minimal_na_substeps,
            dcaap_use_m_kinetics=config.dcaap_use_m_kinetics,
            dcaap_tau_m_ms=config.dcaap_tau_m_ms,
            dcaap_use_h_inactivation=config.dcaap_use_h_inactivation,
            dcaap_tau_h_inact_ms=config.dcaap_tau_h_inact_ms,
            dcaap_tau_h_rec_ms=config.dcaap_tau_h_rec_ms,
            dcaap_h_v_half_mV=config.dcaap_h_v_half_mV,
            dcaap_h_slope_mV=config.dcaap_h_slope_mV,
            dcaap_use_repol_current=config.dcaap_use_repol_current,
            dcaap_g_repol_nS=config.dcaap_g_repol_nS,
            dcaap_tau_r_ms=config.dcaap_tau_r_ms,
            dcaap_e_repol_mV=config.dcaap_e_repol_mV,
            dcaap_use_refractory=config.dcaap_use_refractory,
            dcaap_tau_ref_ms=config.dcaap_tau_ref_ms,
            dcaap_ref_gain=config.dcaap_ref_gain,
            c_dend_pF=35.0 * scale,
            g_leak_dend_nS=2.0 * scale,
            g_axial_dend_soma_nS=12.0 * scale,
        )
        # For learned routing, we wire all_dendrites so alpha[ch, dend] can softly route across K branches
        # without ever hand-encoding input classes to branches.
        core_dend_routing = (
            "all_dendrites"
            if config.routing_mode == "learned"
            else ("one_per_dendrite" if config.routing_mode in ("fixed_one_per_dendrite", "randomized") else "modulo")
        )
        fan_in = int(config.fan_in_per_channel)
        if fan_in < 1:
            raise ValueError(f"fan_in_per_channel must be >= 1, got {fan_in}")
        if config.synapse_profile == "default" and not config.nmda_enabled and fan_in == 1 and not config.synapse_overrides:
            # integrated_core._add_connection already applies g_scale = 1/K for
            # all_dendrites ("learned" routing), so pass the unscaled 55.0 nS
            # total budget here to normalize exactly once (55.0 / K per edge).
            g_bar = 55.0
            syn_delay_ms = 1.0
            adapt_cfg = AdaptationMechanismConfig(g_bar_nS=g_bar)
        else:
            prof = get_synapse_profile(config.synapse_profile)
            if config.synapse_overrides:
                allowed = {f.name for f in dataclasses.fields(prof) if f.name not in ("name", "provenance")}
                unknown = set(config.synapse_overrides.keys()) - allowed
                if unknown:
                    raise ValueError(f"Unknown synapse_overrides keys: {sorted(unknown)}")
                prof = dataclasses.replace(prof, **config.synapse_overrides)
            # Note: integrated_core._add_connection already applies g_scale = 1/K for all_dendrites
            # ("learned" routing), so do NOT divide by K a second time in the opt-in branch.
            g_bar_ampa = prof.g_bar_ampa_nS * fan_in
            if config.nmda_enabled:
                base_nmda = float(config.nmda_g_bar_nS) if config.nmda_g_bar_nS is not None else (
                    prof.g_bar_nmda_nS if prof.g_bar_nmda_nS > 0.0 else 4.35
                )
                g_bar_nmda = base_nmda * fan_in
                tr_nmda = prof.tau_rise_nmda_ms if config.nmda_g_bar_nS is None else config.nmda_tau_rise_ms
                td_nmda = prof.tau_decay_nmda_ms if config.nmda_g_bar_nS is None else config.nmda_tau_decay_ms
            else:
                g_bar_nmda = 0.0
                tr_nmda = config.nmda_tau_rise_ms
                td_nmda = config.nmda_tau_decay_ms
            syn_delay_ms = prof.delay_ms
            adapt_cfg = AdaptationMechanismConfig(
                g_bar_nS=g_bar_ampa,
                u_baseline=prof.u_baseline,
                tau_d_ms=prof.tau_d_ms,
                tau_f_ms=prof.tau_f_ms,
                facilitation_enabled=prof.facilitation_enabled,
                tau_decay_ms=prof.tau_decay_ampa_ms,
                tau_rise_ms=prof.tau_rise_ampa_ms,
                g_bar_nmda_nS=g_bar_nmda,
                tau_rise_nmda_ms=tr_nmda,
                tau_decay_nmda_ms=td_nmda,
            )

        self._core_cfg = IntegratedNetworkConfig(
            num_inputs=NUM_CHANNELS,
            precision_policy=self.policy.mode,
            seed=self.model_init_seed,
            solver=SolverConfig(dt_ms=DT_MS, adex_substeps=4, dtype="float64"),
            layers=(
                LayerConfig(
                    num_columns=1,
                    units_per_column=self.num_out,
                    unit=out_unit,
                ),
            ),
            routing=(
                RoutingConnectionConfig(
                    src_layer=-1,
                    src_column=0,
                    dst_layer=0,
                    dst_column=0,
                    pattern="all_to_all",
                    delays_ms=(syn_delay_ms,),
                    plastic=True,
                    target_compartments=tuple(f"dend_{k}" for k in range(self.K)),
                    dendrite_routing=core_dend_routing,
                ),
            ),
            adaptation=adapt_cfg,
            plasticity=PlasticityMechanismConfig(a5_enabled=True, eta_eff=config.eta_stdp),
            coordination=CoordinationMechanismConfig(op4b_enabled=False),
            readouts=(
                ReadoutHeadConfig(
                    name="default",
                    mode="branch_aware_spike_count",
                    source_layer=0,
                    source_columns=(0,),
                    num_outputs=2,
                ),
            ),
        )
        dev_str = "cuda" if self.policy.mode == "cuda_float64" else "cpu"
        self.core = IntegratedLearningNetwork(self._core_cfg, device=dev_str)
        self.device = self.core.device
        self.dtype = self.policy.state_dtype  # torch.float64

        in_id_to_ch = {int(nid): ch for ch, nid in enumerate(self.core.input_neuron_ids)}
        # Task-agnostic channel-to-dendrite permutation for randomized routing
        if config.routing_mode == "randomized":
            perm = self.rng.permutation(NUM_CHANNELS)
            self.channel_perm = tuple(int(p) for p in perm)
        else:
            self.channel_perm = tuple(range(NUM_CHANNELS))

        # Learned routing logits alpha[ch, dend] in float64 (initialized uniformly = 0.0)
        if config.routing_mode == "learned":
            if config.routing_init_std > 0.0:
                r_rng = np.random.default_rng(self.model_init_seed + 997)
                self.routing_logits = r_rng.normal(
                    0.0, float(config.routing_init_std), size=(NUM_CHANNELS, self.K)
                ).astype(np.float64)
            else:
                self.routing_logits = np.zeros((NUM_CHANNELS, self.K), dtype=np.float64)
            self._init_routing_logits = self.routing_logits.copy()
        else:
            self.routing_logits = None
            self._init_routing_logits = None

        # Phase 5C opt-in context-gated routing modulation & STC consolidation state
        if self.routing_logits is not None and config.routing_context_gating:
            self.ctx_routing_logits: Optional[np.ndarray] = np.zeros(
                (self.num_contexts, NUM_CHANNELS, self.K), dtype=np.float64
            )
            self._init_ctx_routing_logits: Optional[np.ndarray] = self.ctx_routing_logits.copy()
        else:
            self.ctx_routing_logits = None
            self._init_ctx_routing_logits = None

        if self.routing_logits is not None and config.routing_consolidation_mode != "none":
            self.routing_importance: Optional[np.ndarray] = np.zeros((NUM_CHANNELS, self.K), dtype=np.float64)
            self.routing_anchor: Optional[np.ndarray] = None
            self.routing_omega: Optional[np.ndarray] = None
            self.ctx_routing_anchor: Optional[np.ndarray] = None
            self.routing_consolidated: bool = False
        else:
            self.routing_importance = None
            self.routing_anchor = None
            self.routing_omega = None
            self.ctx_routing_anchor = None
            self.routing_consolidated = False

        # Readout feature dimension per output neuron:
        # H3_shared_linear: [spike_count, v_soma_norm] -> 2 per neuron
        # H3_branch_concat / H3_branch_specific: [spike_count, v_soma_norm, v_dend_0..K-1_norm, early, late] -> (4 + K) per neuron
        if config.readout_mode == "H3_shared_linear":
            self.feat_dim = self.num_out * 2
        elif config.readout_mode in ("H3_branch_concat", "H3_branch_specific"):
            if config.temporal_feature_mode == "four_window_dend":
                dend_feat_per_out = 4 * self.K
            elif config.temporal_feature_mode == "two_window_plus_tpeak":
                dend_feat_per_out = 3 * self.K
            elif config.temporal_feature_mode == "two_window_dend":
                dend_feat_per_out = 2 * self.K
            else:
                dend_feat_per_out = self.K
            self.feat_dim = self.num_out * (4 + dend_feat_per_out)
        else:
            self.feat_dim = 0

        if config.readout_mode in ("H3_shared_linear", "H3_branch_concat"):
            ro_rng = np.random.default_rng(self.model_init_seed + 777)
            self.ro_W = ro_rng.normal(0.0, 0.1 / math.sqrt(max(1, self.feat_dim)), size=(2, self.feat_dim)).astype(np.float64)
            self.ro_b = np.zeros((2,), dtype=np.float64)
            self._init_ro_W = self.ro_W.copy()
            self._init_ro_b = self.ro_b.copy()
        elif config.readout_mode == "H3_branch_specific":
            ro_rng = np.random.default_rng(self.model_init_seed + 777)
            self.ro_W = ro_rng.normal(
                0.0, 0.1 / math.sqrt(max(1, self.feat_dim)), size=(self.num_contexts, 2, self.feat_dim)
            ).astype(np.float64)
            self.ro_b = np.zeros((self.num_contexts, 2), dtype=np.float64)
            self._init_ro_W = self.ro_W.copy()
            self._init_ro_b = self.ro_b.copy()
        else:
            self.ro_W = None
            self.ro_b = None
            self._init_ro_W = None
            self._init_ro_b = None

        # Opt-in training-only online feature centering/scaling state (zero test leakage)
        self.feat_ema_mean = np.zeros((max(1, self.feat_dim),), dtype=np.float64)
        self.feat_ema_var = np.ones((max(1, self.feat_dim),), dtype=np.float64)
        self.feat_seen: int = 0

        # Snapshot initial synaptic weights for exact A_to_B_reset control
        self._init_syn_weights = [float(s.w.item()) for s in self.core.net.synapses]
        n_syn = len(self._init_syn_weights)
        if config.weight_consolidation_mode != "none":
            self.w_slow: Optional[np.ndarray] = np.asarray(self._init_syn_weights, dtype=np.float64)
            self.w_fast: Optional[np.ndarray] = (
                np.zeros((n_syn,), dtype=np.float64)
                if config.weight_consolidation_mode == "stc_fast_slow"
                else None
            )
            self.w_ctx: Optional[np.ndarray] = (
                np.zeros((self.num_contexts, n_syn), dtype=np.float64)
                if config.weight_consolidation_mode == "stc_ctx_fast_slow"
                else None
            )
            self.w_tag: Optional[np.ndarray] = np.zeros((n_syn,), dtype=np.float64)
            self.w_anchor: Optional[np.ndarray] = None
            self.w_omega: Optional[np.ndarray] = None
            self.w_consolidated: bool = False
        else:
            self.w_slow = None
            self.w_fast = None
            self.w_ctx = None
            self.w_tag = None
            self.w_anchor = None
            self.w_omega = None
            self.w_consolidated = False
        self._w_post_cons_trials: int = 0
        self._routing_phase_trials: int = 0

        # Distributed internal context state vector c in R^M (Q6 & Q7)
        # Signature dim: 4 early channel counts + 4 late channel counts + 4*4 pairwise co-activity = 24? Keep compact: 8 (early+late) + 6 pairwise = 14
        self.sig_dim = 10 if config.context_signature_mode == "pair_focused" else 14
        self.context_state = np.full((self.num_contexts,), 1.0 / self.num_contexts, dtype=np.float64)
        self.context_prototypes = np.zeros((self.num_contexts, self.sig_dim), dtype=np.float64)
        self.context_counts = np.zeros((self.num_contexts,), dtype=np.float64)

        # Precompute edge -> Optional[(ch, dend_idx)] lookup for input edges only
        self._edge_ch_dend: List[Optional[Tuple[int, int]]] = []
        for edge in self.core.net.edges:
            ch = in_id_to_ch.get(int(edge.pre_id))
            if ch is None:
                self._edge_ch_dend.append(None)
            else:
                comp = edge.target_compartment
                d_idx = int(comp.split("_")[1]) if comp.startswith("dend_") else 0
                self._edge_ch_dend.append((ch, d_idx))

    def accounting(self) -> Phase5Accounting:
        syn_p = sum(1 for p in self.core.net.plasticity if p is not None)
        if self.ro_W is not None and self.ro_b is not None:
            ro_p = int(self.ro_W.size + self.ro_b.size)
            # Binary softmax over 2 classes has 1 independent logit difference per feature + 1 bias diff
            if self.cfg.readout_mode == "H3_branch_specific":
                ro_dof = int(self.num_contexts * (self.feat_dim + 1))
            else:
                ro_dof = int(self.feat_dim + 1)
        else:
            ro_p = 0
            ro_dof = 0

        if self.routing_logits is not None:
            route_p = int(self.routing_logits.size)
            route_dof = int(NUM_CHANNELS * (self.K - 1))
            if self.ctx_routing_logits is not None:
                route_p += int(self.ctx_routing_logits.size)
                route_dof += int(self.num_contexts * NUM_CHANNELS * (self.K - 1))
        else:
            route_p = 0
            route_dof = 0

        cons_state = 0
        if self.routing_importance is not None:
            cons_state = int(2 * self.routing_importance.size)
            if self.ctx_routing_logits is not None:
                cons_state += int(self.ctx_routing_logits.size)
        w_ctx_p = 0
        if self.w_slow is not None:
            cons_state += int(3 * self.w_slow.size)
            if self.w_fast is not None:
                cons_state += int(self.w_fast.size)
            if self.w_ctx is not None:
                w_ctx_p = int(self.w_ctx.size)

        stored = syn_p + w_ctx_p + ro_p + route_p
        func_dof = syn_p + w_ctx_p + ro_dof + route_dof
        ctx_scalars = int(self.context_state.size + self.context_prototypes.size + self.context_counts.size)
        n_kin_vars = int(self.cfg.dcaap_use_m_kinetics) + int(self.cfg.dcaap_use_h_inactivation) + int(self.cfg.dcaap_use_repol_current) + int(self.cfg.dcaap_use_refractory)
        cons_state += int(n_kin_vars * self.num_out * self.K)
        core_acc = self.core.accounting()
        return Phase5Accounting(
            synaptic_trainable_params=syn_p,
            readout_trainable_params=ro_p,
            routing_trainable_params=route_p,
            stored_trainable_params=stored,
            functional_dof=func_dof,
            directed_edges=core_acc.directed_edges,
            compartments=core_acc.total_compartments,
            context_state_scalars=ctx_scalars,
            extra_state_scalars=ctx_scalars + route_p + cons_state + (
                (self.feat_dim if self.cfg.readout_center else 0)
                + (self.feat_dim if self.cfg.readout_scale else 0)
            ),
        )

    def reset_learned_representations(self) -> None:
        """Exact A_to_B_reset control (Q3): reset all learned synaptic, routing, readout, and context state."""
        for syn, w0 in zip(self.core.net.synapses, self._init_syn_weights):
            syn.set_weights(torch.tensor([w0], dtype=self.dtype, device=self.device))
        self.core.reset_trial_state()
        if self.routing_logits is not None and self._init_routing_logits is not None:
            self.routing_logits = self._init_routing_logits.copy()
        if self.ctx_routing_logits is not None and self._init_ctx_routing_logits is not None:
            self.ctx_routing_logits = self._init_ctx_routing_logits.copy()
        if self.routing_importance is not None:
            self.routing_importance.fill(0.0)
            self.routing_anchor = None
            self.routing_omega = None
            self.ctx_routing_anchor = None
            self.routing_consolidated = False
        if self.w_slow is not None:
            self.w_slow = np.asarray(self._init_syn_weights, dtype=np.float64)
            if self.w_fast is not None:
                self.w_fast.fill(0.0)
            if self.w_ctx is not None:
                self.w_ctx.fill(0.0)
            if self.w_tag is not None:
                self.w_tag.fill(0.0)
            self.w_anchor = None
            self.w_omega = None
            self.w_consolidated = False
        self._w_post_cons_trials: int = 0
        if self.ro_W is not None and self._init_ro_W is not None:
            self.ro_W = self._init_ro_W.copy()
        if self.ro_b is not None and self._init_ro_b is not None:
            self.ro_b = self._init_ro_b.copy()
        self.context_state = np.full((self.num_contexts,), 1.0 / self.num_contexts, dtype=np.float64)
        self.context_prototypes.fill(0.0)
        self.context_counts.fill(0.0)
        self.feat_ema_mean.fill(0.0)
        self.feat_ema_var.fill(1.0)
        self.feat_seen = 0

    def consolidate_routing(self) -> None:
        """Synaptic Tagging & Capture (STC) routing consolidation at task boundary."""
        if self.routing_logits is None or self.cfg.routing_consolidation_mode == "none":
            return
        self.routing_anchor = self.routing_logits.copy()
        if self.ctx_routing_logits is not None:
            self.ctx_routing_anchor = self.ctx_routing_logits.copy()
        imp = self.routing_importance if self.routing_importance is not None else np.zeros_like(self.routing_logits)
        max_imp = float(np.max(imp))
        if max_imp > 1e-12:
            self.routing_omega = (imp / max_imp).astype(np.float64)
        else:
            self.routing_omega = np.zeros_like(self.routing_logits)
        self.routing_consolidated = True
        self._routing_phase_trials = 0

    def consolidate_weights(self) -> None:
        """Synaptic Tagging & Capture (STC) weight consolidation at task boundary (Benna-Fusi / Frey-Morris)."""
        if self.w_slow is None or self.cfg.weight_consolidation_mode == "none":
            return
        p_cfg = self.core.net.plasticity[0].cfg if (self.core.net.plasticity and self.core.net.plasticity[0] is not None) else None
        w_min = float(p_cfg.w_min) if p_cfg is not None else 0.0
        w_max = float(p_cfg.w_max) if p_cfg is not None else 2.0
        if self.w_fast is not None:
            self.w_slow = np.clip(self.w_slow + self.w_fast, w_min, w_max)
            self.w_fast.fill(0.0)
        self.w_anchor = self.w_slow.copy()
        tag = self.w_tag if self.w_tag is not None else np.zeros_like(self.w_slow)
        max_tag = float(np.max(tag))
        if max_tag > 1e-12:
            q_floor = float(self.cfg.weight_tag_quantile_floor)
            if q_floor > 0.0:
                thresh = float(np.quantile(tag, min(0.99, q_floor)))
                denom = max(1e-12, max_tag - thresh)
                om = np.clip((tag - thresh) / denom, 0.0, 1.0)
            else:
                om = np.clip(tag / max_tag, 0.0, 1.0)
            pwr = float(self.cfg.weight_tag_sharpen_power)
            if abs(pwr - 1.0) > 1e-9:
                om = np.power(om, pwr)
            self.w_omega = om.astype(np.float64)
        else:
            self.w_omega = np.zeros_like(self.w_slow)
        self.w_consolidated = True
        self._w_post_cons_trials = 0
        for ei, syn in enumerate(self.core.net.synapses):
            syn.set_weights(torch.tensor([float(self.w_slow[ei])], dtype=self.dtype, device=self.device))

    def effective_base_weights(self, c_vec: Optional[np.ndarray] = None) -> np.ndarray:
        """Return effective pre-routing synaptic weights [E]."""
        if self.w_slow is None:
            return np.asarray([float(s.w.item()) for s in self.core.net.synapses], dtype=np.float64)
        p_cfg = self.core.net.plasticity[0].cfg if (self.core.net.plasticity and self.core.net.plasticity[0] is not None) else None
        w_min = float(p_cfg.w_min) if p_cfg is not None else 0.0
        w_max = float(p_cfg.w_max) if p_cfg is not None else 2.0
        w_eff = self.w_slow.copy()
        if self.w_fast is not None:
            w_eff = w_eff + self.w_fast
        if self.w_ctx is not None and c_vec is not None:
            conf = 1.0
            if self.cfg.context_entropy_gate and self.num_contexts > 1:
                cp = np.clip(c_vec, 1e-12, 1.0)
                ent = -float(np.sum(cp * np.log(cp)))
                conf = max(0.0, min(1.0, 1.0 - ent / math.log(float(self.num_contexts))))
            w_eff = w_eff + conf * np.tensordot(c_vec, self.w_ctx, axes=(0, 0))
        return np.clip(w_eff, w_min, w_max)

    def routing_distribution(self, c_vec: Optional[np.ndarray] = None) -> np.ndarray:
        """Return (NUM_CHANNELS, K) routing probability matrix (optionally context-gated)."""
        if self.routing_logits is not None:
            z_raw = self.routing_logits
            if self.ctx_routing_logits is not None and c_vec is not None:
                z_raw = z_raw + np.tensordot(c_vec, self.ctx_routing_logits, axes=(0, 0))
            z = z_raw / max(1e-6, self.cfg.routing_temp)
            z = z - np.max(z, axis=1, keepdims=True)
            e = np.exp(z)
            return e / np.sum(e, axis=1, keepdims=True)
        mat = np.zeros((NUM_CHANNELS, self.K), dtype=np.float64)
        for item in self._edge_ch_dend:
            if item is not None:
                mat[item[0], item[1]] += 1.0
        row_sums = np.maximum(1.0, np.sum(mat, axis=1, keepdims=True))
        return mat / row_sums

    def route_entropy(self) -> float:
        p = self.routing_distribution()
        p_safe = np.clip(p, 1e-12, 1.0)
        ent = -np.sum(p_safe * np.log(p_safe), axis=1)
        return float(np.mean(ent))

    def _trial_signature(self, spikes: np.ndarray) -> np.ndarray:
        """Unsupervised trial input signature (no label access) for context inference."""
        mid = spikes.shape[0] // 2
        early = spikes[:mid].sum(axis=0) / 10.0
        late = spikes[mid:].sum(axis=0) / 10.0
        total = spikes.sum(axis=0) / 10.0
        pairs = []
        for i in range(NUM_CHANNELS):
            for j in range(i + 1, NUM_CHANNELS):
                pairs.append(total[i] * total[j])
        if self.cfg.context_signature_mode == "pair_focused":
            sig = np.concatenate([2.0 * np.asarray(pairs, dtype=np.float64), 0.5 * (late - early)])
        else:
            sig = np.concatenate([early, late, np.asarray(pairs, dtype=np.float64)])
        norm = float(np.linalg.norm(sig))
        if norm > 1e-9:
            sig = sig / norm
        return sig

    def infer_context_state(self, spikes: np.ndarray, oracle_context: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """Compute distributed internal context state c in R^M (Q6, Q7)."""
        if oracle_context is not None and 0 <= oracle_context < self.num_contexts:
            c = np.zeros((self.num_contexts,), dtype=np.float64)
            c[oracle_context] = 1.0
            self.context_state = c
            return c, int(oracle_context)

        active = self.context_counts > 0
        if not np.any(active):
            c = np.full((self.num_contexts,), 1.0 / self.num_contexts, dtype=np.float64)
            self.context_state = c
            return c, 0

        sig = self._trial_signature(spikes)
        sims = np.full((self.num_contexts,), -1.0, dtype=np.float64)
        for m in range(self.num_contexts):
            if active[m]:
                proto = self.context_prototypes[m]
                pnorm = float(np.linalg.norm(proto))
                sims[m] = float(np.dot(sig, proto) / max(1e-9, pnorm))

        # Softmax over cosine similarity with configured temperature (default 0.15)
        temp = float(self.cfg.context_infer_temp)
        z = (sims - np.max(sims)) / temp
        e = np.exp(z) * active.astype(np.float64)
        c_inst = e / max(1e-12, float(np.sum(e)))
        if float(np.max(sims)) < 0.5:
            uniform = np.full((self.num_contexts,), 1.0 / self.num_contexts, dtype=np.float64)
            c_inst = 0.5 * c_inst + 0.5 * uniform

        # Smooth internal state slightly across trials in a stream
        alpha = self.cfg.context_ema
        self.context_state = (1.0 - alpha) * self.context_state + alpha * c_inst
        self.context_state = self.context_state / max(1e-12, float(np.sum(self.context_state)))
        return self.context_state.copy(), int(np.argmax(self.context_state))

    def _update_context_prototype(self, spikes: np.ndarray, context_id: int) -> None:
        if 0 <= context_id < self.num_contexts:
            sig = self._trial_signature(spikes)
            cnt = self.context_counts[context_id]
            self.context_prototypes[context_id] = (self.context_prototypes[context_id] * cnt + sig) / (cnt + 1.0)
            self.context_counts[context_id] = cnt + 1.0

    def _build_readout_features(
        self,
        counts: np.ndarray,
        early_counts: np.ndarray,
        late_counts: np.ndarray,
        v_soma_max: np.ndarray,
        v_dend_max: np.ndarray,
        *,
        t_peak_dend: Optional[np.ndarray] = None,
        dur_m55: Optional[np.ndarray] = None,
        integ_dend: Optional[np.ndarray] = None,
        v_dend_early: Optional[np.ndarray] = None,
        v_dend_late: Optional[np.ndarray] = None,
        v_dend_q4: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build standardized readout feature vector from solver internal state (no test leakage)."""
        c_norm = counts / 5.0
        vs_norm = (v_soma_max + 70.0) / 30.0
        if self.cfg.readout_mode == "H3_shared_linear":
            return np.concatenate([c_norm, vs_norm]).astype(np.float64)
        mode = self.cfg.temporal_feature_mode
        if mode == "peak_only":
            vd_feat = ((v_dend_max + 70.0) / 30.0).reshape(-1)
        elif mode == "time_to_peak" and t_peak_dend is not None:
            vd_feat = (t_peak_dend / DURATION_MS).reshape(-1)
        elif mode == "duration_m55" and dur_m55 is not None:
            vd_feat = (dur_m55 / DURATION_MS).reshape(-1)
        elif mode == "integrated" and integ_dend is not None:
            vd_feat = integ_dend.reshape(-1)
        elif mode == "two_window_dend" and v_dend_early is not None and v_dend_late is not None:
            ve = ((v_dend_early + 70.0) / 30.0).reshape(-1)
            vl = ((v_dend_late + 70.0) / 30.0).reshape(-1)
            vd_feat = np.concatenate([ve, vl])
        elif mode == "two_window_plus_tpeak" and v_dend_early is not None and v_dend_late is not None and t_peak_dend is not None:
            ve = ((v_dend_early + 70.0) / 30.0).reshape(-1)
            vl = ((v_dend_late + 70.0) / 30.0).reshape(-1)
            tp = (t_peak_dend / DURATION_MS).reshape(-1)
            vd_feat = np.concatenate([ve, vl, tp])
        elif mode == "four_window_dend" and v_dend_q4 is not None:
            vd_feat = ((v_dend_q4 + 70.0) / 30.0).reshape(-1)
        else:
            vd_feat = ((v_dend_max + 70.0) / 30.0).reshape(-1)
        e_norm = early_counts / 5.0
        l_norm = late_counts / 5.0
        return np.concatenate([c_norm, vs_norm, vd_feat, e_norm, l_norm]).astype(np.float64)

    def _transform_readout_features(self, feat: np.ndarray, *, learn: bool) -> np.ndarray:
        """Apply opt-in training-only centering/scaling (frozen at evaluation, zero test leakage)."""
        if not (self.cfg.readout_center or self.cfg.readout_scale):
            return feat
        if learn:
            self.feat_seen += 1
            alpha = max(self.cfg.readout_ema_alpha, 1.0 / float(self.feat_seen))
            delta = feat - self.feat_ema_mean
            self.feat_ema_mean = self.feat_ema_mean + alpha * delta
            if self.feat_seen > 1:
                self.feat_ema_var = (1.0 - alpha) * self.feat_ema_var + alpha * (delta ** 2)
        out = feat
        if self.cfg.readout_center:
            out = out - self.feat_ema_mean
        if self.cfg.readout_scale:
            out = out / np.sqrt(np.maximum(self.feat_ema_var, 1e-4))
        return out

    def run_trial(
        self,
        example: TrialExample,
        *,
        learn: bool = False,
        freeze_shared: bool = False,
        use_oracle_context: bool = True,
    ) -> Dict[str, Any]:
        """Run one spike-train trial through the UAN core + Phase 5 routing/readout/context."""
        self.core.reset_trial_state()
        T = example.spikes.shape[0]
        mid = T // 2
        net = self.core.net
        dev = self.device
        td = self.dtype

        # If context-gated routing is enabled, infer distributed context state from input spikes before routing
        pre_c_vec: Optional[np.ndarray] = None
        pre_c_pred: Optional[int] = None
        if self.ctx_routing_logits is not None or self.w_ctx is not None:
            oracle_ctx_pre = example.context_id if (use_oracle_context and example.context_id >= 0) else None
            pre_c_vec, pre_c_pred = self.infer_context_state(example.spikes, oracle_context=oracle_ctx_pre)

        # Apply learned routing gains (and/or opt-in fast-slow / context-gated synaptic weights) during forward pass
        route_p = self.routing_distribution(pre_c_vec) if self.routing_logits is not None else None
        saved_w: Optional[List[float]] = None
        if route_p is not None or self.w_slow is not None:
            saved_w = [float(s.w.item()) for s in net.synapses]
            base_w = self.effective_base_weights(pre_c_vec) if self.w_slow is not None else saved_w
            for ei, item in enumerate(self._edge_ch_dend):
                if route_p is not None and item is not None:
                    ch, d_idx = item
                    w_eff = float(base_w[ei]) * (self.K * float(route_p[ch, d_idx]))
                    net.synapses[ei].set_weights(torch.tensor([w_eff], dtype=td, device=dev))
                elif self.w_slow is not None:
                    net.synapses[ei].set_weights(torch.tensor([float(base_w[ei])], dtype=td, device=dev))

        out_ids = list(self.core.column_neuron_ids[(0, 0)][: self.num_out])
        in_ids = list(self.core.input_neuron_ids)
        pulse_t = torch.tensor([[self.core.config.input_current_pA]], dtype=td, device=dev)

        counts = np.zeros((self.num_out,), dtype=np.float64)
        early_counts = np.zeros((self.num_out,), dtype=np.float64)
        late_counts = np.zeros((self.num_out,), dtype=np.float64)
        v_soma_max = np.full((self.num_out,), -1e9, dtype=np.float64)
        v_dend_max = np.full((self.num_out, self.K), -1e9, dtype=np.float64)
        p_peak = [0.0] * len(net.edges)

        # Keep running maxima on device to avoid per-step GPU->CPU syncs
        v_s_max_t = [torch.full((1,), -1e9, dtype=td, device=dev) for _ in out_ids]
        v_d_max_t = [torch.full((self.K,), -1e9, dtype=td, device=dev) for _ in out_ids]
        need_temp = self.cfg.temporal_feature_mode != "peak_only"
        split35 = int(round(35.0 / DT_MS))
        t_peak_t = [torch.zeros((self.K,), dtype=td, device=dev) for _ in out_ids] if need_temp else None
        dur_m55_t = [torch.zeros((self.K,), dtype=td, device=dev) for _ in out_ids] if need_temp else None
        integ_t = [torch.zeros((self.K,), dtype=td, device=dev) for _ in out_ids] if need_temp else None
        vd_early_t = [torch.full((self.K,), -1e9, dtype=td, device=dev) for _ in out_ids] if need_temp else None
        vd_late_t = [torch.full((self.K,), -1e9, dtype=td, device=dev) for _ in out_ids] if need_temp else None
        need_q4 = self.cfg.temporal_feature_mode == "four_window_dend"
        q4_len = max(1, T // 4)
        vd_q4_t = [torch.full((4, self.K), -1e9, dtype=td, device=dev) for _ in out_ids] if need_q4 else None
        c_early_t = [torch.zeros((1,), dtype=td, device=dev) for _ in out_ids]
        c_late_t = [torch.zeros((1,), dtype=td, device=dev) for _ in out_ids]
        p_peak_t = [torch.zeros((1,), dtype=td, device=dev) for _ in net.edges]

        sp_np = example.spikes
        soma_idxs = [net.neurons[nid].soma_idx for nid in out_ids]
        for t_idx in range(T):
            i_ext_map: Dict[int, torch.Tensor] = {}
            row = sp_np[t_idx]
            for ch in range(NUM_CHANNELS):
                if row[ch] > 0.5:
                    i_ext_map[in_ids[self.channel_perm[ch]]] = pulse_t
            outs = net.step(i_ext_by_neuron=i_ext_map, modulator_delta=0.0, dt_ms=DT_MS)
            for ui, nid in enumerate(out_ids):
                o = outs[nid]
                spk = o.spikes[0].to(td).reshape(1)
                if t_idx < mid:
                    c_early_t[ui] = c_early_t[ui] + spk
                else:
                    c_late_t[ui] = c_late_t[ui] + spk
                v_s_max_t[ui] = torch.maximum(v_s_max_t[ui], o.v_mV[0, soma_idxs[ui]].reshape(1))
                vd_cur = o.v_mV[0, : self.K]
                if need_temp:
                    better = vd_cur > v_d_max_t[ui]
                    t_peak_t[ui] = torch.where(better, torch.full_like(t_peak_t[ui], float(t_idx) * DT_MS), t_peak_t[ui])
                    dur_m55_t[ui] = dur_m55_t[ui] + (vd_cur > -55.0).to(td) * DT_MS
                    integ_t[ui] = integ_t[ui] + torch.clamp(vd_cur + 71.0, min=0.0) * (DT_MS / 1000.0)
                    if t_idx < split35:
                        vd_early_t[ui] = torch.maximum(vd_early_t[ui], vd_cur)
                    else:
                        vd_late_t[ui] = torch.maximum(vd_late_t[ui], vd_cur)
                    if need_q4:
                        qi = min(3, t_idx // q4_len)
                        vd_q4_t[ui][qi] = torch.maximum(vd_q4_t[ui][qi], vd_cur)
                v_d_max_t[ui] = torch.maximum(v_d_max_t[ui], vd_cur)
            if learn and not freeze_shared:
                for ei, plast in enumerate(net.plasticity):
                    if plast is not None:
                        p_peak_t[ei] = torch.maximum(p_peak_t[ei], plast.p.max().reshape(1))

        # Single device->host transfer after trial
        t_peak_np = np.zeros((self.num_out, self.K), dtype=np.float64) if need_temp else None
        dur_m55_np = np.zeros((self.num_out, self.K), dtype=np.float64) if need_temp else None
        integ_np = np.zeros((self.num_out, self.K), dtype=np.float64) if need_temp else None
        vd_early_np = np.zeros((self.num_out, self.K), dtype=np.float64) if need_temp else None
        vd_late_np = np.zeros((self.num_out, self.K), dtype=np.float64) if need_temp else None
        vd_q4_np = np.zeros((self.num_out, 4, self.K), dtype=np.float64) if need_q4 else None
        for ui in range(self.num_out):
            early_counts[ui] = float(c_early_t[ui].item())
            late_counts[ui] = float(c_late_t[ui].item())
            counts[ui] = early_counts[ui] + late_counts[ui]
            v_soma_max[ui] = float(v_s_max_t[ui].item())
            v_dend_max[ui] = v_d_max_t[ui].detach().cpu().numpy()
            if need_temp:
                t_peak_np[ui] = t_peak_t[ui].detach().cpu().numpy()
                dur_m55_np[ui] = dur_m55_t[ui].detach().cpu().numpy()
                integ_np[ui] = integ_t[ui].detach().cpu().numpy()
                vd_early_np[ui] = vd_early_t[ui].detach().cpu().numpy()
                vd_late_np[ui] = vd_late_t[ui].detach().cpu().numpy()
                if need_q4:
                    vd_q4_np[ui] = vd_q4_t[ui].detach().cpu().numpy()
        if learn and not freeze_shared:
            for ei in range(len(net.edges)):
                p_peak[ei] = float(p_peak_t[ei].item())

        # Restore master weights before applying plasticity updates
        if saved_w is not None:
            for ei, w_orig in enumerate(saved_w):
                net.synapses[ei].set_weights(torch.tensor([w_orig], dtype=td, device=dev))

        # Context state (oracle or inferred)
        if pre_c_vec is not None and pre_c_pred is not None:
            c_vec, c_pred = pre_c_vec, pre_c_pred
        else:
            oracle_ctx = example.context_id if (use_oracle_context and example.context_id >= 0) else None
            c_vec, c_pred = self.infer_context_state(example.spikes, oracle_context=oracle_ctx)

        # Readout prediction
        feat: Optional[np.ndarray] = None
        probs: Optional[np.ndarray] = None
        if self.cfg.readout_mode == "H0_spike_count":
            if counts[0] == counts[1]:
                pred = 0 if v_soma_max[0] >= v_soma_max[1] else 1
            else:
                pred = int(np.argmax(counts[:2]))
        elif self.cfg.readout_mode == "H1_branch_tiebreak":
            if counts[0] == counts[1]:
                comb0 = 0.5 * v_soma_max[0] + 0.5 * float(np.max(v_dend_max[0]))
                comb1 = 0.5 * v_soma_max[1] + 0.5 * float(np.max(v_dend_max[1]))
                pred = 0 if comb0 >= comb1 else 1
            else:
                pred = int(np.argmax(counts[:2]))
        elif self.cfg.readout_mode in ("H3_shared_linear", "H3_branch_concat"):
            raw_feat = self._build_readout_features(
                counts, early_counts, late_counts, v_soma_max, v_dend_max,
                t_peak_dend=t_peak_np, dur_m55=dur_m55_np, integ_dend=integ_np,
                v_dend_early=vd_early_np, v_dend_late=vd_late_np, v_dend_q4=vd_q4_np,
            )
            feat = self._transform_readout_features(raw_feat, learn=learn)
            logits = self.ro_W @ feat + self.ro_b
            z = logits - np.max(logits)
            e = np.exp(z)
            probs = e / np.sum(e)
            pred = int(np.argmax(logits))
        elif self.cfg.readout_mode == "H3_branch_specific":
            raw_feat = self._build_readout_features(
                counts, early_counts, late_counts, v_soma_max, v_dend_max,
                t_peak_dend=t_peak_np, dur_m55=dur_m55_np, integ_dend=integ_np,
                v_dend_early=vd_early_np, v_dend_late=vd_late_np, v_dend_q4=vd_q4_np,
            )
            feat = self._transform_readout_features(raw_feat, learn=learn)
            logits = np.zeros((2,), dtype=np.float64)
            for m in range(self.num_contexts):
                logits += c_vec[m] * (self.ro_W[m] @ feat + self.ro_b[m])
            z = logits - np.max(logits)
            e = np.exp(z)
            probs = e / np.sum(e)
            pred = int(np.argmax(logits))
        else:
            raise ValueError(f"Unknown readout mode: {self.cfg.readout_mode}")

        # Online learning updates (strictly when learn=True)
        if learn:
            y = int(example.label)
            if example.context_id >= 0:
                self._update_context_prototype(example.spikes, example.context_id)

            # 1) A5 STDP synaptic update (unless shared weights are frozen for T3)
            p_cfg = self.core.config.plasticity
            if not freeze_shared and p_cfg.a5_enabled:
                out_map = {nid: ui for ui, nid in enumerate(out_ids)}
                for ei, edge in enumerate(net.edges):
                    plast = net.plasticity[ei]
                    if plast is None:
                        continue
                    ui = out_map.get(edge.post_id, 0)
                    if ui == y:
                        delta = 1.0 if pred != y else 0.25
                    else:
                        delta = -1.0 if (counts[ui] > 0 or pred != y) else -0.15
                    w_old = float(net.synapses[ei].w.item())
                    e_eff = float(plast.e.item())
                    if p_cfg.subthreshold_eligibility and counts[ui] == 0 and delta > 0.0:
                        v_th = float(net.neurons[edge.post_id].cfg.v_thresh_ais_mV)
                        dep_frac = max(0.0, min(1.0, (v_soma_max[ui] - p_cfg.v_rest_mV) / max(1.0, v_th - p_cfg.v_rest_mV)))
                        e_eff = p_cfg.subthreshold_scale * p_peak[ei] * dep_frac
                    e_eff = max(-p_cfg.e_clip, min(p_cfg.e_clip, e_eff))
                    dw = p_cfg.eta_eff * delta * e_eff
                    if self.w_slow is None:
                        w_new = max(p_cfg.w_min, min(p_cfg.w_max, w_old + dw))
                        net.synapses[ei].set_weights(torch.tensor([w_new], dtype=td, device=dev))
                    else:
                        if self.w_tag is not None and (not self.w_consolidated) and pred == y:
                            self.w_tag[ei] += dw * dw
                        if not self.w_consolidated:
                            self.w_slow[ei] = max(p_cfg.w_min, min(p_cfg.w_max, float(self.w_slow[ei]) + dw))
                            net.synapses[ei].set_weights(torch.tensor([float(self.w_slow[ei])], dtype=td, device=dev))
                        else:
                            omega_e = float(self.w_omega[ei]) if self.w_omega is not None else 0.0
                            anch_e = float(self.w_anchor[ei]) if self.w_anchor is not None else float(self.w_slow[ei])
                            delay_n = int(self.cfg.weight_cons_delay_trials)
                            ramp = 1.0 if delay_n <= 0 else min(1.0, float(self._w_post_cons_trials) / float(delay_n))
                            split = float(self.cfg.weight_fast_split)
                            damp = 1.0 - ramp * float(self.cfg.weight_cons_damp) * omega_e
                            restore = ramp * float(self.cfg.weight_cons_lambda) * omega_e * (float(self.w_slow[ei]) - anch_e)
                            if self.cfg.weight_shared_knowledge_mode:
                                shared_frac = 1.0 - omega_e * split
                                dw_slow = damp * shared_frac * dw - restore
                                fast_gain = omega_e * ((1.0 - damp * shared_frac) if self.cfg.weight_ctx_full_plasticity else split)
                            else:
                                dw_slow = damp * (1.0 - split) * dw - restore
                                fast_gain = (1.0 - damp * (1.0 - split)) if self.cfg.weight_ctx_full_plasticity else split
                            self.w_slow[ei] = max(p_cfg.w_min, min(p_cfg.w_max, float(self.w_slow[ei]) + dw_slow))
                            fclip = float(self.cfg.weight_fast_clip)
                            if self.w_fast is not None:
                                dec = 1.0 - float(self.cfg.weight_fast_decay)
                                self.w_fast[ei] = max(-fclip, min(fclip, dec * float(self.w_fast[ei]) + fast_gain * dw))
                                w_sync = max(p_cfg.w_min, min(p_cfg.w_max, float(self.w_slow[ei]) + float(self.w_fast[ei])))
                            elif self.w_ctx is not None:
                                for m in range(self.num_contexts):
                                    cm = float(c_vec[m])
                                    if cm > 1e-6:
                                        self.w_ctx[m, ei] = max(-fclip, min(fclip, float(self.w_ctx[m, ei]) + cm * fast_gain * dw))
                                w_sync = float(self.w_slow[ei])
                            else:
                                w_sync = float(self.w_slow[ei])
                            net.synapses[ei].set_weights(torch.tensor([w_sync], dtype=td, device=dev))

                if self.w_slow is not None and self.w_consolidated:
                    self._w_post_cons_trials += 1

            # 2) Online readout update (H3_*)
            if feat is not None and probs is not None and self.ro_W is not None and self.ro_b is not None:
                y_oh = np.zeros((2,), dtype=np.float64)
                y_oh[y] = 1.0
                err = probs - y_oh  # dL/dlogits for cross-entropy
                lr = self.cfg.lr_readout
                if self.cfg.readout_scale:
                    lr = lr / (1.0 + float(np.dot(feat, feat)) / max(1.0, float(len(feat))))
                l2 = self.cfg.l2_readout
                bl2 = self.cfg.readout_bias_l2
                if self.cfg.readout_mode == "H3_branch_specific":
                    for m in range(self.num_contexts):
                        cm = float(c_vec[m])
                        if cm > 1e-6:
                            self.ro_W[m] -= lr * (cm * np.outer(err, feat) + l2 * self.ro_W[m])
                            self.ro_b[m] -= lr * (cm * err + bl2 * self.ro_b[m])
                    np.clip(self.ro_W, -5.0, 5.0, out=self.ro_W)
                    np.clip(self.ro_b, -5.0, 5.0, out=self.ro_b)
                else:
                    self.ro_W -= lr * (np.outer(err, feat) + l2 * self.ro_W)
                    self.ro_b -= lr * (err + bl2 * self.ro_b)
                    np.clip(self.ro_W, -5.0, 5.0, out=self.ro_W)
                    np.clip(self.ro_b, -5.0, 5.0, out=self.ro_b)

            # 3) Online task-agnostic learned routing update (Q8 / WP3)
            staged_frozen = (
                int(self.cfg.routing_freeze_first_n_trials) > 0
                and self._routing_phase_trials < int(self.cfg.routing_freeze_first_n_trials)
            )
            self._routing_phase_trials += 1
            if self.routing_logits is not None and (not freeze_shared) and (not staged_frozen):
                reward = 1.0 if pred == y else -1.0
                ch_act = example.spikes.sum(axis=0)
                ch_act = ch_act / max(1.0, float(np.max(ch_act)))
                branch_raw = np.mean((v_dend_max + 70.0) / 30.0, axis=0)
                branch_c = branch_raw - float(np.mean(branch_raw))
                rmode = self.cfg.routing_grad_mode
                if rmode == "default":
                    grad = np.outer(ch_act, branch_c)
                    self.routing_logits += self.cfg.lr_routing * reward * grad - 1e-3 * self.routing_logits
                elif rmode == "input_dependent":
                    b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                    grad = np.outer(ch_act, b_z)
                    self.routing_logits += self.cfg.lr_routing * reward * grad - 1e-3 * self.routing_logits
                elif rmode == "competitive_wta":
                    b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                    eb = np.exp((b_z - np.max(b_z)) / 0.5)
                    wta = eb / np.sum(eb) - (1.0 / self.K)
                    grad = np.outer(ch_act, wta)
                    self.routing_logits += self.cfg.lr_routing * reward * grad - 1e-3 * self.routing_logits
                elif rmode == "corr_hebbian":
                    rp = self.routing_distribution()
                    # Correlation between active channels and currently routed branch activity + homeostatic balance
                    b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                    grad = np.outer(ch_act, b_z) * rp
                    grad = grad - np.mean(grad, axis=0, keepdims=True)
                    self.routing_logits += self.cfg.lr_routing * grad - 1e-3 * self.routing_logits
                elif rmode == "combined":
                    # Miehl et al. (2023): symmetry breaking + competition + correlation + homeostatic stability
                    b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                    eb = np.exp((b_z - np.max(b_z)) / 0.5)
                    wta = eb / np.sum(eb) - (1.0 / self.K)
                    ch_c = ch_act - float(np.mean(ch_act))
                    grad = np.outer(ch_c, wta)
                    grad = grad - np.mean(grad, axis=0, keepdims=True)
                    r_eff = 1.0 if pred == y else -0.25
                    raw_step = self.cfg.lr_routing * (0.5 * grad + 0.5 * r_eff * np.outer(ch_act, wta))
                    if self.ctx_routing_logits is None and self.cfg.routing_consolidation_mode == "none":
                        self.routing_logits += raw_step - 2e-3 * self.routing_logits
                    else:
                        if self.routing_importance is not None and (not self.routing_consolidated) and pred == y:
                            self.routing_importance += raw_step * raw_step
                        split = float(self.cfg.routing_ctx_split) if self.ctx_routing_logits is not None else 0.0
                        shared_step = (1.0 - split) * raw_step
                        if self.routing_consolidated and self.routing_omega is not None and self.routing_anchor is not None:
                            damp = 1.0 - float(self.cfg.routing_cons_damp) * self.routing_omega
                            restore = float(self.cfg.routing_cons_lambda) * self.routing_omega * (
                                self.routing_logits - self.routing_anchor
                            )
                            self.routing_logits += damp * shared_step - restore - 2e-3 * self.routing_logits
                        else:
                            self.routing_logits += shared_step - 2e-3 * self.routing_logits
                        if self.ctx_routing_logits is not None:
                            for m in range(self.num_contexts):
                                cm = float(c_vec[m])
                                if cm > 1e-6:
                                    c_step = cm * split * raw_step
                                    if self.routing_consolidated and self.routing_omega is not None and self.ctx_routing_anchor is not None:
                                        c_restore = float(self.cfg.routing_cons_lambda) * self.routing_omega * (
                                            self.ctx_routing_logits[m] - self.ctx_routing_anchor[m]
                                        )
                                        self.ctx_routing_logits[m] += c_step - c_restore - 2e-3 * self.ctx_routing_logits[m]
                                    else:
                                        self.ctx_routing_logits[m] += c_step - 2e-3 * self.ctx_routing_logits[m]
                            np.clip(self.ctx_routing_logits, -3.0, 3.0, out=self.ctx_routing_logits)
                np.clip(self.routing_logits, -3.0, 3.0, out=self.routing_logits)

        return {
            "pred": pred,
            "correct": int(pred == example.label),
            "context_pred": c_pred,
            "context_state": c_vec.tolist(),
        }

    def evaluate_trials(
        self,
        trials: Sequence[TrialExample],
        *,
        use_oracle_context: bool = True,
    ) -> Dict[str, float]:
        t0 = time.perf_counter()
        correct = 0
        ctx_correct = 0
        ctx_total = 0
        for ex in trials:
            r = self.run_trial(ex, learn=False, use_oracle_context=use_oracle_context)
            correct += r["correct"]
            if ex.context_id >= 0:
                ctx_total += 1
                if r["context_pred"] == ex.context_id:
                    ctx_correct += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n = max(1, len(trials))
        return {
            "acc": correct / n,
            "context_id_acc": (ctx_correct / ctx_total) if ctx_total > 0 else 0.0,
            "ms_per_trial": elapsed_ms / n,
        }


# ---------------------------------------------------------------------------
# Conventional Baselines (Equivalent Raw Spike-Train Information)
# ---------------------------------------------------------------------------


def _extract_baseline_features(
    trials: Sequence[TrialExample],
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for ex in trials:
        sp = ex.spikes
        if mode == "count_4":
            xs.append(sp.sum(axis=0))
        elif mode == "two_window_8":
            # Early [0, 35 ms) and Late [35, 120 ms]
            split = int(round(35.0 / DT_MS))
            xs.append(np.concatenate([sp[:split].sum(axis=0), sp[split:].sum(axis=0)]))
        elif mode == "four_window_16":
            qlen = sp.shape[0] // 4
            xs.append(np.concatenate([sp[q * qlen : (q + 1) * qlen].sum(axis=0) for q in range(4)]))
        elif mode == "gru_bins_16":
            # 16 bins of 5 ms (10 steps each) -> shape (16, 4)
            binned = sp.reshape(16, 10, NUM_CHANNELS).sum(axis=1)
            xs.append(binned)
        else:
            raise ValueError(f"Unknown feature mode: {mode}")
        ys.append(ex.label)
    X = torch.tensor(np.asarray(xs, dtype=np.float32), dtype=torch.float32)
    Y = torch.tensor(np.asarray(ys, dtype=np.int64), dtype=torch.long)
    return X, Y


class _MeanPoolGRU(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 8, num_classes: int = 2) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pooled = out.mean(dim=1)
        return self.head(pooled)


def _build_baseline_model(baseline_name: str, seed: int) -> Tuple[nn.Module, str, int, int]:
    """Return (model, feature_mode, stored_params, functional_dof)."""
    torch.manual_seed(seed)
    if baseline_name == "Baseline_Linear_Count_8p":
        m = nn.Linear(4, 2, bias=False)
        stored = sum(p.numel() for p in m.parameters())  # 8
        dof = 4  # binary linear without bias: 4 independent weight differences
        return m, "count_4", stored, dof
    if baseline_name == "Baseline_Linear_TwoWindow_16p":
        m = nn.Linear(8, 2, bias=False)
        stored = sum(p.numel() for p in m.parameters())  # 16
        dof = 8
        return m, "two_window_8", stored, dof
    if baseline_name == "Baseline_Linear_FourWindow_32p":
        m = nn.Linear(16, 2, bias=False)
        stored = sum(p.numel() for p in m.parameters())  # 32
        dof = 16
        return m, "four_window_16", stored, dof
    if baseline_name == "Baseline_MLP_TwoWindow":
        m = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
        stored = sum(p.numel() for p in m.parameters())  # 90
        dof = stored - 9  # binary output layer reduces 18 -> 9 independent differences
        return m, "two_window_8", stored, dof
    if baseline_name == "Baseline_GRU_MeanPool_Audited":
        m = _MeanPoolGRU(4, 8, 2)
        stored = sum(p.numel() for p in m.parameters())  # 354
        dof = stored - 9
        return m, "gru_bins_16", stored, dof
    raise ValueError(f"Unknown baseline: {baseline_name}")


def _train_torch_model(
    model: nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    epochs: int = 50,
    lr: float = 1e-2,
    freeze_backbone: bool = False,
) -> None:
    if len(X) == 0:
        return
    if freeze_backbone:
        params = list(model.head.parameters()) if hasattr(model, "head") else (
            list(model[-1].parameters()) if isinstance(model, nn.Sequential) else list(model.parameters())
        )
    else:
        params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X), Y)
        loss.backward()
        opt.step()


def _eval_torch_model(model: nn.Module, X: torch.Tensor, Y: torch.Tensor) -> Tuple[float, float]:
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
        acc = float((preds == Y).float().mean().item())
    ms_per_trial = (time.perf_counter() - t0) * 1000.0 / max(1, len(X))
    return acc, ms_per_trial


# ---------------------------------------------------------------------------
# Transfer Metrics & Harness
# ---------------------------------------------------------------------------


def compute_examples_to_threshold(curve: Dict[int, float], tau: float) -> Optional[int]:
    """Smallest checkpoint t >= 10 where Acc_B(t) >= tau and Acc_B(60) >= tau."""
    if curve.get(60, 0.0) < tau:
        return None
    for t in (20, 40, 60):
        if curve.get(t, 0.0) >= tau:
            return t
    return None


def compute_aulc(curve: Dict[int, float], checkpoints: Tuple[int, ...] = (20, 40, 60)) -> float:
    vals = [curve[t] for t in checkpoints]
    return float(np.mean(vals))


def compute_routing_telemetry(
    route_before: np.ndarray,
    route_after_a: np.ndarray,
    route_after_b: np.ndarray,
    *,
    route_a_before: Optional[np.ndarray] = None,
    route_a_after: Optional[np.ndarray] = None,
    route_b_after: Optional[np.ndarray] = None,
    omega: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute WP4 routing specialization, utilization, and stability metrics."""
    def _row_ent(p: np.ndarray) -> float:
        ps = np.clip(p, 1e-12, 1.0)
        return float(np.mean(-np.sum(ps * np.log(ps), axis=1)))

    def _util(p: np.ndarray) -> Tuple[float, int]:
        marg = np.mean(p, axis=0)
        ms = np.clip(marg, 1e-12, 1.0)
        h_col = float(-np.sum(ms * np.log(ms)))
        return float(np.exp(h_col)), int(np.sum(marg >= 0.10))

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        fa, fb = a.ravel(), b.ravel()
        na, nb = float(np.linalg.norm(fa)), float(np.linalg.norm(fb))
        if na < 1e-12 or nb < 1e-12:
            return 1.0
        return float(np.dot(fa, fb) / (na * nb))

    eff_a, act_a = _util(route_after_a)
    eff_b, act_b = _util(route_after_b)
    top1_a = np.argmax(route_after_a, axis=1)
    top1_b = np.argmax(route_after_b, axis=1)
    out_dict: Dict[str, float] = {
        "entropy_after_a": _row_ent(route_after_a),
        "entropy_after_b": _row_ent(route_after_b),
        "max_concentration_after_a": float(np.mean(np.max(route_after_a, axis=1))),
        "max_concentration_after_b": float(np.mean(np.max(route_after_b, axis=1))),
        "effective_branches_after_a": eff_a,
        "effective_branches_after_b": eff_b,
        "active_branches_after_a": float(act_a),
        "active_branches_after_b": float(act_b),
        "init_l1_shift": float(np.mean(np.abs(route_after_a - route_before))),
        "l1_shift_a_to_b": float(np.mean(np.abs(route_after_b - route_after_a))),
        "cosine_stability_a_to_b": _cos(route_after_a, route_after_b),
        "top1_preservation_a_to_b": float(np.mean(top1_a == top1_b)),
    }
    if route_a_before is not None and route_a_after is not None and route_b_after is not None:
        diff_a = np.abs(route_a_after - route_a_before)
        if omega is not None and float(np.sum(omega)) > 1e-12:
            prot_l1 = float(np.sum(omega * diff_a) / np.sum(omega))
        else:
            prot_l1 = float(np.mean(diff_a))
        task_b_adapt = float(np.mean(np.abs(route_b_after - route_a_before)))
        out_dict["protected_l1_drift_a"] = prot_l1
        out_dict["protected_cosine_a"] = _cos(route_a_before, route_a_after)
        out_dict["task_b_adaptation_l1"] = task_b_adapt
        out_dict["selectivity_ratio"] = float(task_b_adapt / max(1e-6, prot_l1))
    return out_dict


def compute_weight_telemetry(
    w_after_a: np.ndarray,
    w_after_b: np.ndarray,
    *,
    w_omega: Optional[np.ndarray] = None,
    w_fast: Optional[np.ndarray] = None,
    w_ctx: Optional[np.ndarray] = None,
    w_min: float = 0.0,
    w_max: float = 2.0,
) -> Dict[str, float]:
    """Compute WP1 synaptic-weight drift, selective protection, and saturation telemetry."""
    diff = np.abs(w_after_b - w_after_a)
    span = max(1e-9, w_max - w_min)
    sat = float(np.mean((w_after_b <= w_min + 0.02 * span) | (w_after_b >= w_max - 0.02 * span)))
    if w_omega is not None and float(np.sum(w_omega)) > 1e-12:
        prot_d = float(np.sum(w_omega * diff) / np.sum(w_omega))
        inv = 1.0 - w_omega
        unprot_d = float(np.sum(inv * diff) / np.sum(inv)) if float(np.sum(inv)) > 1e-12 else 0.0
    else:
        prot_d = float(np.mean(diff))
        unprot_d = prot_d
    fast_norm = 0.0
    if w_fast is not None:
        fast_norm = float(np.linalg.norm(w_fast))
    elif w_ctx is not None:
        fast_norm = float(np.linalg.norm(w_ctx))
    return {
        "w_l1_drift_ab": float(np.mean(diff)),
        "w_protected_drift": prot_d,
        "w_unprotected_drift": unprot_d,
        "w_saturation_frac": sat,
        "w_fast_norm": fast_norm,
    }


def run_uan_transfer_seed(
    cfg: Phase5Config,
    pair_id: TaskPairId,
    seeds: SeedBundle,
    ladder: bool = False,
) -> Dict[str, Any]:
    """Run A_to_B, B_from_scratch, A_to_B_reset, A_to_B_frozen_shared, and context suite for one seed."""
    ckpts = LADDER_CHECKPOINTS if ladder else CHECKPOINTS
    ladder_endpoints = {6, 12, 30, 60} if ladder else set()
    ds = generate_pair_dataset(pair_id, seeds)
    t_start = time.perf_counter()

    # 1) A_to_B
    net_ab = Phase5TransferNetwork(cfg, model_init_seed=seeds.model_init_seed)
    acc_info = net_ab.accounting()
    route_before = net_ab.routing_distribution().copy()
    for ex in ds["train_a"]:
        net_ab.run_trial(ex, learn=True, use_oracle_context=True)
    acc_a_before = net_ab.evaluate_trials(ds["test_a"], use_oracle_context=True)["acc"]
    c_a_oh = np.zeros((cfg.num_contexts,), dtype=np.float64)
    c_a_oh[0] = 1.0
    c_b_oh = np.zeros((cfg.num_contexts,), dtype=np.float64)
    c_b_oh[min(1, cfg.num_contexts - 1)] = 1.0
    route_after_a = net_ab.routing_distribution().copy()
    route_a_before = net_ab.routing_distribution(c_a_oh).copy()
    net_ab.consolidate_routing()
    net_ab.consolidate_weights()
    w_after_a = net_ab.w_slow.copy() if net_ab.w_slow is not None else np.asarray([float(s.w.item()) for s in net_ab.core.net.synapses], dtype=np.float64)

    curve_ab: Dict[int, float] = {0: net_ab.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]}
    ladder_a_after: Dict[int, float] = {}
    ladder_route_snap: Dict[int, np.ndarray] = {}
    for idx, ex in enumerate(ds["train_b"], start=1):
        net_ab.run_trial(ex, learn=True, use_oracle_context=True)
        if idx in ckpts:
            saved_c = net_ab.context_state.copy()
            curve_ab[idx] = net_ab.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]
            if idx in ladder_endpoints:
                net_ab.context_state = saved_c.copy()
                ladder_a_after[idx] = net_ab.evaluate_trials(ds["test_a"], use_oracle_context=True)["acc"]
                ladder_route_snap[idx] = net_ab.routing_distribution().copy()
            if ladder:
                net_ab.context_state = saved_c

    eval_a_after_oracle = net_ab.evaluate_trials(ds["test_a"], use_oracle_context=True)
    eval_b_final_oracle = net_ab.evaluate_trials(ds["test_b"], use_oracle_context=True)
    eval_a_inferred = net_ab.evaluate_trials(ds["test_a"], use_oracle_context=False)
    eval_b_inferred = net_ab.evaluate_trials(ds["test_b"], use_oracle_context=False)
    eval_unknown = net_ab.evaluate_trials(ds["unknown_trials"], use_oracle_context=False)
    eval_transition = net_ab.evaluate_trials(ds["transition_trials"], use_oracle_context=False)

    route_after_b = net_ab.routing_distribution().copy()
    route_shift_ab = float(np.mean(np.abs(route_after_b - route_after_a)))
    route_ent = net_ab.route_entropy()

    # 2) B_from_scratch
    net_sc = Phase5TransferNetwork(cfg, model_init_seed=seeds.model_init_seed)
    curve_sc: Dict[int, float] = {0: net_sc.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]}
    for idx, ex in enumerate(ds["train_b"], start=1):
        net_sc.run_trial(ex, learn=True, use_oracle_context=True)
        if idx in ckpts:
            saved_c = net_sc.context_state.copy()
            curve_sc[idx] = net_sc.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]
            if ladder:
                net_sc.context_state = saved_c

    # 3) A_to_B_reset (Q3 control)
    net_rs = Phase5TransferNetwork(cfg, model_init_seed=seeds.model_init_seed)
    for ex in ds["train_a"]:
        net_rs.run_trial(ex, learn=True, use_oracle_context=True)
    net_rs.reset_learned_representations()
    curve_rs: Dict[int, float] = {0: net_rs.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]}
    for idx, ex in enumerate(ds["train_b"], start=1):
        net_rs.run_trial(ex, learn=True, use_oracle_context=True)
        if idx in ckpts:
            saved_c = net_rs.context_state.copy()
            curve_rs[idx] = net_rs.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]
            if ladder:
                net_rs.context_state = saved_c

    # 4) A_to_B_frozen_shared (T3 diagnostic)
    net_fr = Phase5TransferNetwork(cfg, model_init_seed=seeds.model_init_seed)
    for ex in ds["train_a"]:
        net_fr.run_trial(ex, learn=True, use_oracle_context=True)
    net_fr.consolidate_routing()
    curve_fr: Dict[int, float] = {0: net_fr.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]}
    for idx, ex in enumerate(ds["train_b"], start=1):
        net_fr.run_trial(ex, learn=True, freeze_shared=True, use_oracle_context=True)
        if idx in ckpts:
            saved_c = net_fr.context_state.copy()
            curve_fr[idx] = net_fr.evaluate_trials(ds["test_b"], use_oracle_context=True)["acc"]
            if ladder:
                net_fr.context_state = saved_c

    total_wall_s = time.perf_counter() - t_start

    aulc_ab = compute_aulc(curve_ab)
    aulc_sc = compute_aulc(curve_sc)
    aulc_rs = compute_aulc(curve_rs)
    aulc_fr = compute_aulc(curve_fr)
    acc_b_ab = curve_ab[60]
    acc_b_sc = curve_sc[60]
    acc_a_after = eval_a_after_oracle["acc"]
    delta_b = acc_b_ab - acc_b_sc
    delta_aulc = aulc_ab - aulc_sc

    return {
        "model_family": "UAN_online_float64",
        "config": cfg.to_dict(),
        "pair_id": pair_id,
        "seeds": seeds.to_dict(),
        "accounting": acc_info.to_dict(),
        "acc_a_before": acc_a_before,
        "acc_a_after": acc_a_after,
        "forgetting": acc_a_before - acc_a_after,
        "acc_b_ab": acc_b_ab,
        "acc_b_scratch": acc_b_sc,
        "acc_b_reset": curve_rs[60],
        "acc_b_frozen_shared": curve_fr[60],
        "joint": 0.5 * (acc_a_after + acc_b_ab),
        "aulc_ab": aulc_ab,
        "aulc_scratch": aulc_sc,
        "aulc_reset": aulc_rs,
        "aulc_frozen_shared": aulc_fr,
        "delta_b_final": delta_b,
        "delta_aulc": delta_aulc,
        "delta_vs_reset_aulc": aulc_ab - aulc_rs,
        "negative_transfer": bool(delta_b < -0.02 or delta_aulc < -0.02),
        "e70_ab": compute_examples_to_threshold(curve_ab, 0.70),
        "e70_scratch": compute_examples_to_threshold(curve_sc, 0.70),
        "e80_ab": compute_examples_to_threshold(curve_ab, 0.80),
        "e80_scratch": compute_examples_to_threshold(curve_sc, 0.80),
        "curve_ab": {str(k): v for k, v in curve_ab.items()},
        "curve_scratch": {str(k): v for k, v in curve_sc.items()},
        "curve_reset": {str(k): v for k, v in curve_rs.items()},
        "curve_frozen_shared": {str(k): v for k, v in curve_fr.items()},
        "context_eval": {
            "acc_a_oracle": eval_a_after_oracle["acc"],
            "acc_b_oracle": eval_b_final_oracle["acc"],
            "acc_a_inferred": eval_a_inferred["acc"],
            "acc_b_inferred": eval_b_inferred["acc"],
            "context_id_acc_a": eval_a_inferred["context_id_acc"],
            "context_id_acc_b": eval_b_inferred["context_id_acc"],
            "acc_unknown": eval_unknown["acc"],
            "acc_transition": eval_transition["acc"],
            "context_id_acc_transition": eval_transition["context_id_acc"],
        },
        "routing_metrics": (
            compute_routing_telemetry(
                route_before,
                route_after_a,
                route_after_b,
                route_a_before=route_a_before,
                route_a_after=net_ab.routing_distribution(c_a_oh).copy(),
                route_b_after=net_ab.routing_distribution(c_b_oh).copy(),
                omega=net_ab.routing_omega,
            )
            if (ladder or cfg.weight_consolidation_mode != "none")
            else compute_routing_telemetry(route_before, route_after_a, route_after_b)
        ),
        **({
            "weight_metrics": compute_weight_telemetry(
                w_after_a,
                net_ab.w_slow.copy() if net_ab.w_slow is not None else np.asarray([float(s.w.item()) for s in net_ab.core.net.synapses], dtype=np.float64),
                w_omega=net_ab.w_omega,
                w_fast=net_ab.w_fast,
                w_ctx=net_ab.w_ctx,
            ),
        } if (ladder or cfg.weight_consolidation_mode != "none") else {}),
        **({
            "ladder": {
                tier: {
                    "budget": int(t_pts[-1]),
                    "checkpoints": list(t_pts),
                    "aulc_ab": compute_aulc(curve_ab, t_pts),
                    "aulc_scratch": compute_aulc(curve_sc, t_pts),
                    "aulc_frozen_shared": compute_aulc(curve_fr, t_pts),
                    "delta_aulc": compute_aulc(curve_ab, t_pts) - compute_aulc(curve_sc, t_pts),
                    "delta_aulc_frozen_shared": compute_aulc(curve_fr, t_pts) - compute_aulc(curve_sc, t_pts),
                    "acc_b_ab": curve_ab[t_pts[-1]],
                    "acc_b_scratch": curve_sc[t_pts[-1]],
                    "acc_b_frozen_shared": curve_fr[t_pts[-1]],
                    "delta_b_final": curve_ab[t_pts[-1]] - curve_sc[t_pts[-1]],
                    "acc_a_after": ladder_a_after[t_pts[-1]],
                    "forgetting": acc_a_before - ladder_a_after[t_pts[-1]],
                    "joint": 0.5 * (ladder_a_after[t_pts[-1]] + curve_ab[t_pts[-1]]),
                    "negative_transfer": bool(
                        (curve_ab[t_pts[-1]] - curve_sc[t_pts[-1]]) < -0.02
                        or (compute_aulc(curve_ab, t_pts) - compute_aulc(curve_sc, t_pts)) < -0.02
                    ),
                    "routing_telemetry": compute_routing_telemetry(route_before, route_after_a, ladder_route_snap[t_pts[-1]]),
                }
                for tier, t_pts in LADDER_BUDGETS.items()
            }
        } if ladder else {}),
        "runtime": {
            "training_procedure": "one_pass_online_float64",
            "precision_mode": cfg.precision_mode,
            "device": str(net_ab.device),
            "total_wall_s": total_wall_s,
            "inference_ms_per_trial": eval_b_final_oracle["ms_per_trial"],
        },
    }


def run_baseline_transfer_seed(
    baseline_name: str,
    pair_id: TaskPairId,
    seeds: SeedBundle,
    ladder: bool = False,
) -> Dict[str, Any]:
    """Run conventional baseline under identical A_to_B, B_from_scratch, A_to_B_reset, A_to_B_frozen_shared."""
    ckpts = LADDER_CHECKPOINTS if ladder else CHECKPOINTS
    ladder_endpoints = {6, 12, 30, 60} if ladder else set()
    ds = generate_pair_dataset(pair_id, seeds)
    t_start = time.perf_counter()

    m_ab, feat_mode, stored_p, func_dof = _build_baseline_model(baseline_name, seeds.model_init_seed)
    Xa_tr, Ya_tr = _extract_baseline_features(ds["train_a"], feat_mode)
    Xa_te, Ya_te = _extract_baseline_features(ds["test_a"], feat_mode)
    Xb_tr, Yb_tr = _extract_baseline_features(ds["train_b"], feat_mode)
    Xb_te, Yb_te = _extract_baseline_features(ds["test_b"], feat_mode)

    # 1) A_to_B: train on A, then evaluate B learning curve by fine-tuning from A snapshot at each checkpoint t
    _train_torch_model(m_ab, Xa_tr, Ya_tr, epochs=50, lr=1e-2)
    acc_a_before, _ = _eval_torch_model(m_ab, Xa_te, Ya_te)
    state_after_a = {k: v.clone() for k, v in m_ab.state_dict().items()}

    curve_ab: Dict[int, float] = {}
    ladder_a_after: Dict[int, float] = {}
    acc_a_after = acc_a_before
    inf_ms = 0.0
    for t in ckpts:
        m_tmp, _, _, _ = _build_baseline_model(baseline_name, seeds.model_init_seed)
        m_tmp.load_state_dict(state_after_a)
        if t > 0:
            _train_torch_model(m_tmp, Xb_tr[:t], Yb_tr[:t], epochs=50, lr=1e-2)
        acc_b_t, ms_t = _eval_torch_model(m_tmp, Xb_te, Yb_te)
        curve_ab[t] = acc_b_t
        if t in ladder_endpoints:
            ladder_a_after[t], _ = _eval_torch_model(m_tmp, Xa_te, Ya_te)
        if t == 60:
            acc_a_after = ladder_a_after[60] if 60 in ladder_a_after else _eval_torch_model(m_tmp, Xa_te, Ya_te)[0]
            inf_ms = ms_t

    # 2) B_from_scratch
    curve_sc: Dict[int, float] = {}
    for t in ckpts:
        m_sc, _, _, _ = _build_baseline_model(baseline_name, seeds.model_init_seed)
        if t > 0:
            _train_torch_model(m_sc, Xb_tr[:t], Yb_tr[:t], epochs=50, lr=1e-2)
        curve_sc[t], _ = _eval_torch_model(m_sc, Xb_te, Yb_te)

    # 3) A_to_B_reset (re-initialized to exact initial seed -> matches B_from_scratch)
    curve_rs = dict(curve_sc)

    # 4) A_to_B_frozen_shared (T3)
    curve_fr: Dict[int, float] = {}
    for t in ckpts:
        m_fr, _, _, _ = _build_baseline_model(baseline_name, seeds.model_init_seed)
        m_fr.load_state_dict(state_after_a)
        if t > 0:
            _train_torch_model(m_fr, Xb_tr[:t], Yb_tr[:t], epochs=50, lr=1e-2, freeze_backbone=True)
        curve_fr[t], _ = _eval_torch_model(m_fr, Xb_te, Yb_te)

    total_wall_s = time.perf_counter() - t_start
    aulc_ab = compute_aulc(curve_ab)
    aulc_sc = compute_aulc(curve_sc)
    delta_b = curve_ab[60] - curve_sc[60]
    delta_aulc = aulc_ab - aulc_sc

    return {
        "model_family": "Conventional_fullbatch_float32",
        "baseline_name": baseline_name,
        "pair_id": pair_id,
        "seeds": seeds.to_dict(),
        "accounting": {
            "stored_trainable_params": stored_p,
            "functional_dof": func_dof,
            "feature_mode": feat_mode,
        },
        "acc_a_before": acc_a_before,
        "acc_a_after": acc_a_after,
        "forgetting": acc_a_before - acc_a_after,
        "acc_b_ab": curve_ab[60],
        "acc_b_scratch": curve_sc[60],
        "acc_b_reset": curve_rs[60],
        "acc_b_frozen_shared": curve_fr[60],
        "joint": 0.5 * (acc_a_after + curve_ab[60]),
        "aulc_ab": aulc_ab,
        "aulc_scratch": aulc_sc,
        "aulc_reset": compute_aulc(curve_rs),
        "aulc_frozen_shared": compute_aulc(curve_fr),
        "delta_b_final": delta_b,
        "delta_aulc": delta_aulc,
        "delta_vs_reset_aulc": aulc_ab - compute_aulc(curve_rs),
        "negative_transfer": bool(delta_b < -0.02 or delta_aulc < -0.02),
        "e70_ab": compute_examples_to_threshold(curve_ab, 0.70),
        "e70_scratch": compute_examples_to_threshold(curve_sc, 0.70),
        "e80_ab": compute_examples_to_threshold(curve_ab, 0.80),
        "e80_scratch": compute_examples_to_threshold(curve_sc, 0.80),
        "curve_ab": {str(k): v for k, v in curve_ab.items()},
        "curve_scratch": {str(k): v for k, v in curve_sc.items()},
        "curve_reset": {str(k): v for k, v in curve_rs.items()},
        "curve_frozen_shared": {str(k): v for k, v in curve_fr.items()},
        **({
            "ladder": {
                tier: {
                    "budget": int(t_pts[-1]),
                    "checkpoints": list(t_pts),
                    "aulc_ab": compute_aulc(curve_ab, t_pts),
                    "aulc_scratch": compute_aulc(curve_sc, t_pts),
                    "aulc_frozen_shared": compute_aulc(curve_fr, t_pts),
                    "delta_aulc": compute_aulc(curve_ab, t_pts) - compute_aulc(curve_sc, t_pts),
                    "delta_aulc_frozen_shared": compute_aulc(curve_fr, t_pts) - compute_aulc(curve_sc, t_pts),
                    "acc_b_ab": curve_ab[t_pts[-1]],
                    "acc_b_scratch": curve_sc[t_pts[-1]],
                    "acc_b_frozen_shared": curve_fr[t_pts[-1]],
                    "delta_b_final": curve_ab[t_pts[-1]] - curve_sc[t_pts[-1]],
                    "acc_a_after": ladder_a_after[t_pts[-1]],
                    "forgetting": acc_a_before - ladder_a_after[t_pts[-1]],
                    "joint": 0.5 * (ladder_a_after[t_pts[-1]] + curve_ab[t_pts[-1]]),
                    "negative_transfer": bool(
                        (curve_ab[t_pts[-1]] - curve_sc[t_pts[-1]]) < -0.02
                        or (compute_aulc(curve_ab, t_pts) - compute_aulc(curve_sc, t_pts)) < -0.02
                    ),
                }
                for tier, t_pts in LADDER_BUDGETS.items()
            }
        } if ladder else {}),
        "runtime": {
            "training_procedure": "50_epoch_fullbatch_adam_float32",
            "precision_mode": "cpu_float32",
            "device": "cpu",
            "total_wall_s": total_wall_s,
            "inference_ms_per_trial": inf_ms,
        },
    }
