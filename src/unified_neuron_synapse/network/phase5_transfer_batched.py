"""Opt-in batched CUDA/CPU float64 execution for v0.8.0 Phase 5 transfer experiments.

Batches across B independent experiments (leading batch dimension B) while keeping every
member's neuron states, synaptic weights, STP (u, x), delayed release queue, A5 STDP
eligibility traces, routing logits, readout parameters, context state, and RNG streams
completely isolated.

Preserves exact scalar equations, update ordering, per-neuron AdEx adaptive substepping,
delayed event arrival timing, and learning rules without modifying the scalar reference
implementation in `phase5_transfer.py`.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from unified_neuron_synapse.compartments.nonlinearities import dcaap_has_kinetics, dcaap_kinetic_step, dendritic_active_current, nmda_mg_block
from unified_neuron_synapse.neuron.unified_neuron import _minimal_na_kv_kinetics, _minimal_na_nav_kinetics
from unified_neuron_synapse.network.phase5_transfer import (
    CHECKPOINTS,
    DT_MS,
    DURATION_MS,
    LADDER_BUDGETS,
    LADDER_CHECKPOINTS,
    NUM_CHANNELS,
    Phase5Accounting,
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    TaskPairId,
    TrialExample,
    compute_aulc,
    compute_examples_to_threshold,
    compute_routing_telemetry,
    compute_weight_telemetry,
    generate_pair_dataset,
)
from unified_neuron_synapse.precision import PrecisionPolicy, PrecisionPolicyError


class BatchedPhase5TransferNetwork:
    """Batched Phase 5 UAN executing B independent experiments in lockstep on float64 tensors."""

    def __init__(
        self,
        config: Phase5Config,
        model_init_seeds: Sequence[int],
    ) -> None:
        if len(model_init_seeds) == 0:
            raise ValueError("model_init_seeds must be non-empty")

        self.cfg = config
        self.model_init_seeds = [int(s) for s in model_init_seeds]
        self.B = len(self.model_init_seeds)

        # Enforce precision policy: pure float32 online learning is forbidden (Q9)
        self.policy = PrecisionPolicy(mode=config.precision_mode)
        if self.policy.mode == "float32_inference_only":
            raise PrecisionPolicyError("Pure float32 online learning is prohibited in Phase 5 (Decision Q9).")
        if self.policy.mode == "cuda_float64" and not torch.cuda.is_available():
            raise RuntimeError("cuda_float64 requested but CUDA is not available.")

        self.device = torch.device("cuda" if self.policy.mode == "cuda_float64" else "cpu")
        self.dtype = self.policy.state_dtype  # torch.float64

        self.K = int(config.num_dendrites)
        self.num_out = int(config.num_output_neurons)
        self.num_contexts = int(config.num_contexts)
        self.n_comp_out = self.K + 2
        self.soma_idx = self.K
        self.ais_idx = self.K + 1

        # Build lightweight CPU scalar instances ONLY to extract bit-identical initial weights,
        # channel permutations, readout parameters, routing logits, and structural configs.
        cpu_cfg = Phase5Config(**{**config.to_dict(), "precision_mode": "cpu_float64"})
        ref_nets = [Phase5TransferNetwork(cpu_cfg, model_init_seed=s) for s in self.model_init_seeds]
        ref0 = ref_nets[0]
        self._accounting: Phase5Accounting = ref0.accounting()
        self._core_plasticity_cfg = ref0.core.config.plasticity
        self.input_current_pA = float(ref0.core.config.input_current_pA)

        mc0 = ref0.core.net
        in_ids = list(ref0.core.input_neuron_ids)
        out_ids = list(ref0.core.column_neuron_ids[(0, 0)][: self.num_out])
        in_id_to_ch = {int(nid): ch for ch, nid in enumerate(in_ids)}
        out_id_to_idx = {int(nid): ui for ui, nid in enumerate(out_ids)}

        # Input LIF neuron config (all 4 input neurons share identical config)
        self.in_cfg = mc0.neurons[in_ids[0]].cfg
        self.out_cfg = mc0.neurons[out_ids[0]].cfg
        self.solver_cfg = mc0.solver
        self.syn_cfg = mc0.synapses[0].cfg
        self.plast_cfg = mc0.plasticity[0].cfg

        # Edge topology
        self.E = len(mc0.edges)
        edge_pre_ch = []
        edge_post_out = []
        edge_dend_idx = []
        edge_plastic_mask = []
        for ei, edge in enumerate(mc0.edges):
            ch = in_id_to_ch[int(edge.pre_id)]
            ui = out_id_to_idx[int(edge.post_id)]
            comp = edge.target_compartment
            d_idx = int(comp.split("_")[1]) if comp.startswith("dend_") else 0
            edge_pre_ch.append(ch)
            edge_post_out.append(ui)
            edge_dend_idx.append(d_idx)
            edge_plastic_mask.append(mc0.plasticity[ei] is not None)

        self.edge_pre_ch = torch.tensor(edge_pre_ch, dtype=torch.long, device=self.device)
        self.edge_post_out = torch.tensor(edge_post_out, dtype=torch.long, device=self.device)
        self.edge_dend_idx = torch.tensor(edge_dend_idx, dtype=torch.long, device=self.device)
        self.edge_plastic_mask = torch.tensor(edge_plastic_mask, dtype=torch.bool, device=self.device)
        self._edge_post_out_np = np.asarray(edge_post_out, dtype=np.int64)
        self._edge_pre_ch_np = np.asarray(edge_pre_ch, dtype=np.int64)
        self._edge_dend_idx_np = np.asarray(edge_dend_idx, dtype=np.int64)
        self._edge_plastic_np = np.asarray(edge_plastic_mask, dtype=bool)

        # Incidence matrix [E, num_out * n_comp_out] for exact conductance scatter-add
        inc = torch.zeros((self.E, self.num_out * self.n_comp_out), dtype=self.dtype, device=self.device)
        for ei in range(self.E):
            col = edge_post_out[ei] * self.n_comp_out + edge_dend_idx[ei]
            inc[ei, col] = 1.0
        self._edge_to_out_comp = inc

        # Bi-exponential normalization factor (1.0 when tau_rise_ms == 0)
        if self.syn_cfg.tau_rise_ms > 0.0:
            tr = self.syn_cfg.tau_rise_ms
            td_s = self.syn_cfg.tau_decay_ms
            t_peak = (tr * td_s / (td_s - tr)) * math.log(td_s / tr)
            self._biexp_norm = 1.0 / (math.exp(-t_peak / td_s) - math.exp(-t_peak / tr))
        else:
            self._biexp_norm = 1.0

        self._has_nmda = self.syn_cfg.g_bar_nmda_nS > 0.0
        if self._has_nmda and self.syn_cfg.tau_rise_nmda_ms > 0.0:
            tr_n, td_n = self.syn_cfg.tau_rise_nmda_ms, self.syn_cfg.tau_decay_nmda_ms
            t_pk_n = (tr_n * td_n / (td_n - tr_n)) * math.log(td_n / tr_n)
            self._biexp_norm_nmda = 1.0 / (math.exp(-t_pk_n / td_n) - math.exp(-t_pk_n / tr_n))
        else:
            self._biexp_norm_nmda = 1.0
        self._is_minimal_na = self.out_cfg.spike_mode == "minimal_na"

        # Output neuron compartment parameter vectors [n_comp_out]
        c_list = [self.out_cfg.c_dend_pF] * self.K + [self.out_cfg.c_soma_pF, self.out_cfg.c_ais_pF]
        gl_list = [self.out_cfg.g_leak_dend_nS] * self.K + [self.out_cfg.g_leak_soma_nS, self.out_cfg.g_leak_ais_nS]
        self.C_out = torch.tensor(c_list, dtype=self.dtype, device=self.device)
        self.g_L_out = torch.tensor(gl_list, dtype=self.dtype, device=self.device)
        self.E_L_out = torch.full((self.n_comp_out,), self.out_cfg.e_leak_mV, dtype=self.dtype, device=self.device)
        self.g_L_E_L_out = self.g_L_out * self.E_L_out

        # Ring buffer size Q for delayed presynaptic arrivals
        self.Q = max(4, int(math.ceil(self.syn_cfg.delay_ms / DT_MS)) + 3)

        # Per-member channel permutations [B, NUM_CHANNELS]
        self.channel_perms = np.asarray([r.channel_perm for r in ref_nets], dtype=np.int64)
        # Inverse mapping: for input channel ch, it injects into input neuron channel_perm[ch]
        self._perm_inv = np.zeros_like(self.channel_perms)
        for b in range(self.B):
            for ch in range(NUM_CHANNELS):
                self._perm_inv[b, self.channel_perms[b, ch]] = ch

        # Initial & current synaptic weights [B, E] on device
        init_w = np.asarray([r._init_syn_weights for r in ref_nets], dtype=np.float64)
        self._init_w = torch.tensor(init_w, dtype=self.dtype, device=self.device)
        self.w = self._init_w.clone()
        if config.weight_consolidation_mode != "none":
            self.w_slow: Optional[np.ndarray] = init_w.copy()
            self.w_fast: Optional[np.ndarray] = (
                np.zeros((self.B, self.E), dtype=np.float64)
                if config.weight_consolidation_mode == "stc_fast_slow"
                else None
            )
            self.w_ctx: Optional[np.ndarray] = (
                np.zeros((self.B, self.num_contexts, self.E), dtype=np.float64)
                if config.weight_consolidation_mode == "stc_ctx_fast_slow"
                else None
            )
            self.w_tag: Optional[np.ndarray] = np.zeros((self.B, self.E), dtype=np.float64)
            self.w_anchor: Optional[np.ndarray] = np.zeros((self.B, self.E), dtype=np.float64)
            self.w_omega: Optional[np.ndarray] = np.zeros((self.B, self.E), dtype=np.float64)
            self.w_consolidated: np.ndarray = np.zeros((self.B,), dtype=bool)
            self._w_post_cons_trials: np.ndarray = np.zeros((self.B,), dtype=np.int64)
            self._routing_phase_trials: np.ndarray = np.zeros((self.B,), dtype=np.int64)
        else:
            self.w_slow = None
            self.w_fast = None
            self.w_ctx = None
            self.w_tag = None
            self.w_anchor = None
            self.w_omega = None
            self.w_consolidated = np.zeros((self.B,), dtype=bool)
            self._w_post_cons_trials = np.zeros((self.B,), dtype=np.int64)
            self._routing_phase_trials = np.zeros((self.B,), dtype=np.int64)

        # Learned routing logits [B, NUM_CHANNELS, K]
        if config.routing_mode == "learned":
            self.routing_logits: Optional[np.ndarray] = np.stack(
                [r._init_routing_logits.copy() for r in ref_nets], axis=0
            )
            self._init_routing_logits: Optional[np.ndarray] = self.routing_logits.copy()
        else:
            self.routing_logits = None
            self._init_routing_logits = None

        # Phase 5C opt-in context-gated routing & STC consolidation state [B, ...]
        if self.routing_logits is not None and config.routing_context_gating:
            self.ctx_routing_logits: Optional[np.ndarray] = np.zeros(
                (self.B, self.num_contexts, NUM_CHANNELS, self.K), dtype=np.float64
            )
            self._init_ctx_routing_logits: Optional[np.ndarray] = self.ctx_routing_logits.copy()
        else:
            self.ctx_routing_logits = None
            self._init_ctx_routing_logits = None

        if self.routing_logits is not None and config.routing_consolidation_mode != "none":
            self.routing_importance: Optional[np.ndarray] = np.zeros((self.B, NUM_CHANNELS, self.K), dtype=np.float64)
            self.routing_anchor: Optional[np.ndarray] = np.zeros((self.B, NUM_CHANNELS, self.K), dtype=np.float64)
            self.routing_omega: Optional[np.ndarray] = np.zeros((self.B, NUM_CHANNELS, self.K), dtype=np.float64)
            self.ctx_routing_anchor: Optional[np.ndarray] = (
                np.zeros((self.B, self.num_contexts, NUM_CHANNELS, self.K), dtype=np.float64)
                if self.ctx_routing_logits is not None
                else None
            )
            self.routing_consolidated: np.ndarray = np.zeros((self.B,), dtype=bool)
        else:
            self.routing_importance = None
            self.routing_anchor = None
            self.routing_omega = None
            self.ctx_routing_anchor = None
            self.routing_consolidated = np.zeros((self.B,), dtype=bool)

        # Readout parameters [B, ...]
        self.feat_dim = ref0.feat_dim
        if config.readout_mode in ("H3_shared_linear", "H3_branch_concat", "H3_branch_specific"):
            self.ro_W: Optional[np.ndarray] = np.stack([r._init_ro_W.copy() for r in ref_nets], axis=0)
            self.ro_b: Optional[np.ndarray] = np.stack([r._init_ro_b.copy() for r in ref_nets], axis=0)
            self._init_ro_W: Optional[np.ndarray] = self.ro_W.copy()
            self._init_ro_b: Optional[np.ndarray] = self.ro_b.copy()
        else:
            self.ro_W = None
            self.ro_b = None
            self._init_ro_W = None
            self._init_ro_b = None

        # Distributed internal context state per member
        self.sig_dim = 10 if config.context_signature_mode == "pair_focused" else 14
        self.context_state = np.full((self.B, self.num_contexts), 1.0 / self.num_contexts, dtype=np.float64)
        self.context_prototypes = np.zeros((self.B, self.num_contexts, self.sig_dim), dtype=np.float64)
        self.context_counts = np.zeros((self.B, self.num_contexts), dtype=np.float64)
        self.feat_ema_mean = np.zeros((self.B, max(1, self.feat_dim)), dtype=np.float64)
        self.feat_ema_var = np.ones((self.B, max(1, self.feat_dim)), dtype=np.float64)
        self.feat_seen = np.zeros((self.B,), dtype=np.int64)

        # Allocate dynamic trial state tensors on device
        self.reset_trial_state()

    def accounting(self) -> Phase5Accounting:
        return self._accounting

    def reset_trial_state(self) -> None:
        """Reset membrane, STP, receptor buffers, delayed queues, and STDP traces; preserve weights."""
        B, E, Q = self.B, self.E, self.Q
        dev, td = self.device, self.dtype

        self.v_in = torch.full((B, NUM_CHANNELS), self.in_cfg.e_leak_mV, dtype=td, device=dev)
        self.ref_in = torch.zeros((B, NUM_CHANNELS), dtype=td, device=dev)

        self.v_out = torch.full((B, self.num_out, self.n_comp_out), self.out_cfg.e_leak_mV, dtype=td, device=dev)
        self.w_a_out = torch.zeros((B, self.num_out), dtype=td, device=dev)
        self.ref_out = torch.zeros((B, self.num_out), dtype=td, device=dev)
        self.soma_ap_g = torch.zeros((B, self.num_out), dtype=td, device=dev)
        self.dcaap_m = torch.zeros((B, self.num_out, self.K), dtype=td, device=dev)
        self.dcaap_h = torch.ones((B, self.num_out, self.K), dtype=td, device=dev)
        self.dcaap_r = torch.zeros((B, self.num_out, self.K), dtype=td, device=dev)
        self.dcaap_ref = torch.zeros((B, self.num_out, self.K), dtype=td, device=dev)

        self.u = torch.full((B, E), self.syn_cfg.u_baseline, dtype=td, device=dev)
        self.x = torch.ones((B, E), dtype=td, device=dev)
        self.last_stp_t_ms = torch.zeros((B, E), dtype=td, device=dev)

        self.s_decay = torch.zeros((B, E), dtype=td, device=dev)
        self.sw_decay = torch.zeros((B, E), dtype=td, device=dev)
        self.s_rise = torch.zeros((B, E), dtype=td, device=dev)
        self.sw_rise = torch.zeros((B, E), dtype=td, device=dev)
        if self._has_nmda:
            self.sw_nmda_decay = torch.zeros((B, E), dtype=td, device=dev)
            self.sw_nmda_rise = torch.zeros((B, E), dtype=td, device=dev)
        if self._is_minimal_na:
            v0_t = torch.full((B, self.num_out), self.out_cfg.e_leak_mV, dtype=td, device=dev)
            self.m_na_out, _, self.h_na_out, _ = _minimal_na_nav_kinetics(v0_t)
            self.n_k_out, _ = _minimal_na_kv_kinetics(v0_t)
            self.in_spike_out = torch.zeros((B, self.num_out), dtype=torch.bool, device=dev)

        self.q_valid = torch.zeros((B, E, Q), dtype=torch.bool, device=dev)
        self.q_t_arr = torch.zeros((B, E, Q), dtype=td, device=dev)
        self.q_rel = torch.zeros((B, E, Q), dtype=td, device=dev)
        self.q_wcap = torch.zeros((B, E, Q), dtype=td, device=dev)

        self.p = torch.zeros((B, E), dtype=td, device=dev)
        self.r = torch.zeros((B, E), dtype=td, device=dev)
        self.e = torch.zeros((B, E), dtype=td, device=dev)

        self.t_ms = 0.0

    def reset_learned_representations(self, member_indices: Optional[Sequence[int]] = None) -> None:
        """Reset all learned synaptic, routing, readout, and context state for selected (or all) members."""
        idxs = list(range(self.B)) if member_indices is None else [int(i) for i in member_indices]
        idx_t = torch.tensor(idxs, dtype=torch.long, device=self.device)
        self.w[idx_t] = self._init_w[idx_t].clone()
        if member_indices is None:
            self.reset_trial_state()
        if self.routing_logits is not None and self._init_routing_logits is not None:
            self.routing_logits[idxs] = self._init_routing_logits[idxs].copy()
        if self.ctx_routing_logits is not None and self._init_ctx_routing_logits is not None:
            self.ctx_routing_logits[idxs] = self._init_ctx_routing_logits[idxs].copy()
        if self.routing_importance is not None:
            self.routing_importance[idxs] = 0.0
            self.routing_anchor[idxs] = 0.0
            self.routing_omega[idxs] = 0.0
            if self.ctx_routing_anchor is not None:
                self.ctx_routing_anchor[idxs] = 0.0
            self.routing_consolidated[idxs] = False
        if self.w_slow is not None:
            init_w_np = self._init_w.detach().cpu().numpy()
            self.w_slow[idxs] = init_w_np[idxs].copy()
            if self.w_fast is not None:
                self.w_fast[idxs] = 0.0
            if self.w_ctx is not None:
                self.w_ctx[idxs] = 0.0
            if self.w_tag is not None:
                self.w_tag[idxs] = 0.0
            if self.w_anchor is not None:
                self.w_anchor[idxs] = 0.0
            if self.w_omega is not None:
                self.w_omega[idxs] = 0.0
            self.w_consolidated[idxs] = False
            self._w_post_cons_trials[idxs] = 0
            self._routing_phase_trials[idxs] = 0
        if self.ro_W is not None and self._init_ro_W is not None:
            self.ro_W[idxs] = self._init_ro_W[idxs].copy()
        if self.ro_b is not None and self._init_ro_b is not None:
            self.ro_b[idxs] = self._init_ro_b[idxs].copy()
        self.context_state[idxs] = 1.0 / self.num_contexts
        self.context_prototypes[idxs] = 0.0
        self.context_counts[idxs] = 0.0
        self.feat_ema_mean[idxs] = 0.0
        self.feat_ema_var[idxs] = 1.0
        self.feat_seen[idxs] = 0

    def consolidate_routing(self, member_indices: Optional[Sequence[int]] = None) -> None:
        """STC routing consolidation for selected (or all) batch members."""
        if self.routing_logits is None or self.cfg.routing_consolidation_mode == "none":
            return
        idxs = list(range(self.B)) if member_indices is None else [int(i) for i in member_indices]
        for b in idxs:
            self.routing_anchor[b] = self.routing_logits[b].copy()
            if self.ctx_routing_logits is not None and self.ctx_routing_anchor is not None:
                self.ctx_routing_anchor[b] = self.ctx_routing_logits[b].copy()
            imp = self.routing_importance[b]
            max_imp = float(np.max(imp))
            if max_imp > 1e-12:
                self.routing_omega[b] = (imp / max_imp).astype(np.float64)
            else:
                self.routing_omega[b] = 0.0
            self.routing_consolidated[b] = True
            self._routing_phase_trials[b] = 0

    def consolidate_weights(self, member_indices: Optional[Sequence[int]] = None) -> None:
        """STC synaptic weight consolidation for selected (or all) batch members."""
        if self.w_slow is None or self.cfg.weight_consolidation_mode == "none":
            return
        idxs = list(range(self.B)) if member_indices is None else [int(i) for i in member_indices]
        w_min = float(self.plast_cfg.w_min) if self.plast_cfg is not None else 0.0
        w_max = float(self.plast_cfg.w_max) if self.plast_cfg is not None else 2.0
        w_np = self.w.detach().cpu().numpy()
        for b in idxs:
            if self.w_fast is not None:
                self.w_slow[b] = np.clip(self.w_slow[b] + self.w_fast[b], w_min, w_max)
                self.w_fast[b] = 0.0
            self.w_anchor[b] = self.w_slow[b].copy()
            tag = self.w_tag[b]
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
                self.w_omega[b] = om.astype(np.float64)
            else:
                self.w_omega[b] = 0.0
            self.w_consolidated[b] = True
            self._w_post_cons_trials[b] = 0
            w_np[b] = self.w_slow[b]
        self.w = torch.tensor(w_np, dtype=self.dtype, device=self.device)

    def routing_distribution(self, c_vecs: Optional[np.ndarray] = None) -> np.ndarray:
        """Return [B, NUM_CHANNELS, K] routing probability matrices (optionally context-gated)."""
        if self.routing_logits is not None:
            z_raw = self.routing_logits
            if self.ctx_routing_logits is not None and c_vecs is not None:
                z_raw = z_raw + np.einsum("bm,bmck->bck", c_vecs, self.ctx_routing_logits)
            z = z_raw / max(1e-6, self.cfg.routing_temp)
            z = z - np.max(z, axis=2, keepdims=True)
            e = np.exp(z)
            return e / np.sum(e, axis=2, keepdims=True)
        mat = np.zeros((NUM_CHANNELS, self.K), dtype=np.float64)
        for ch, d_idx in zip(self._edge_pre_ch_np, self._edge_dend_idx_np):
            mat[ch, d_idx] += 1.0
        row_sums = np.maximum(1.0, np.sum(mat, axis=1, keepdims=True))
        base = mat / row_sums
        return np.broadcast_to(base[None, :, :], (self.B, NUM_CHANNELS, self.K)).copy()

    def route_entropy(self) -> np.ndarray:
        p = self.routing_distribution()
        p_safe = np.clip(p, 1e-12, 1.0)
        ent = -np.sum(p_safe * np.log(p_safe), axis=2)
        return np.mean(ent, axis=1)

    def _trial_signature(self, spikes: np.ndarray) -> np.ndarray:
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

    def _infer_context_member(
        self, b: int, spikes: np.ndarray, oracle_context: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        if oracle_context is not None and 0 <= oracle_context < self.num_contexts:
            c = np.zeros((self.num_contexts,), dtype=np.float64)
            c[oracle_context] = 1.0
            self.context_state[b] = c
            return c, int(oracle_context)

        active = self.context_counts[b] > 0
        if not np.any(active):
            c = np.full((self.num_contexts,), 1.0 / self.num_contexts, dtype=np.float64)
            self.context_state[b] = c
            return c, 0

        sig = self._trial_signature(spikes)
        sims = np.full((self.num_contexts,), -1.0, dtype=np.float64)
        for m in range(self.num_contexts):
            if active[m]:
                proto = self.context_prototypes[b, m]
                pnorm = float(np.linalg.norm(proto))
                sims[m] = float(np.dot(sig, proto) / max(1e-9, pnorm))

        temp = float(self.cfg.context_infer_temp)
        z = (sims - np.max(sims)) / temp
        e = np.exp(z) * active.astype(np.float64)
        c_inst = e / max(1e-12, float(np.sum(e)))
        if float(np.max(sims)) < 0.5:
            uniform = np.full((self.num_contexts,), 1.0 / self.num_contexts, dtype=np.float64)
            c_inst = 0.5 * c_inst + 0.5 * uniform

        alpha = self.cfg.context_ema
        self.context_state[b] = (1.0 - alpha) * self.context_state[b] + alpha * c_inst
        self.context_state[b] = self.context_state[b] / max(1e-12, float(np.sum(self.context_state[b])))
        return self.context_state[b].copy(), int(np.argmax(self.context_state[b]))

    def _update_context_prototype_member(self, b: int, spikes: np.ndarray, context_id: int) -> None:
        if 0 <= context_id < self.num_contexts:
            sig = self._trial_signature(spikes)
            cnt = self.context_counts[b, context_id]
            self.context_prototypes[b, context_id] = (
                self.context_prototypes[b, context_id] * cnt + sig
            ) / (cnt + 1.0)
            self.context_counts[b, context_id] = cnt + 1.0

    def _build_readout_features_member(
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

    def _transform_readout_features_member(self, b: int, feat: np.ndarray, *, learn: bool) -> np.ndarray:
        if not (self.cfg.readout_center or self.cfg.readout_scale):
            return feat
        if learn:
            self.feat_seen[b] += 1
            alpha = max(self.cfg.readout_ema_alpha, 1.0 / float(self.feat_seen[b]))
            delta = feat - self.feat_ema_mean[b]
            self.feat_ema_mean[b] = self.feat_ema_mean[b] + alpha * delta
            if self.feat_seen[b] > 1:
                self.feat_ema_var[b] = (1.0 - alpha) * self.feat_ema_var[b] + alpha * (delta ** 2)
        out = feat
        if self.cfg.readout_center:
            out = out - self.feat_ema_mean[b]
        if self.cfg.readout_scale:
            out = out / np.sqrt(np.maximum(self.feat_ema_var[b], 1e-4))
        return out

    def _solve_star_schur(
        self,
        diag_vals: torch.Tensor,
        rhs: torch.Tensor,
        ais_clamped: torch.Tensor,
        ais_clamp_v: float,
    ) -> torch.Tensor:
        """Exact O(K) analytical Schur-complement solve for star-coupled (dendrites <-> soma <-> AIS)."""
        K = self.K
        s = self.soma_idx
        a = self.ais_idx
        g_ds = self.out_cfg.g_axial_dend_soma_nS
        g_sa = self.out_cfg.g_axial_soma_ais_nS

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

    def _adex_substep_loop(
        self,
        v0: torch.Tensor,
        w_a0: torch.Tensor,
        ref0: torch.Tensor,
        soma_ap0: torch.Tensor,
        g_syn_tot_base: torch.Tensor,
        g_syn_e_base: torch.Tensor,
        rhs_const: torch.Tensor,
        dt: float,
        n_sub: int,
        t_start: float,
        has_soma_ap: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run n_sub exact Backward-Euler AdEx substeps on flat [M, n_comp_out] tensors."""
        M = v0.shape[0]
        idx_a = self.ais_idx
        sub_dt = dt / n_sub
        C_inv_dt = self.C_out / sub_dt
        diag_base = (C_inv_dt + self.g_L_out).unsqueeze(0)
        exp_w = math.exp(-sub_dt / self.out_cfg.tau_w_ais_ms)
        thresh_v = self.out_cfg.v_peak_ais_mV

        v = v0
        w_a = w_a0
        ref = ref0
        soma_ap = soma_ap0
        spiked = torch.zeros((M,), dtype=torch.bool, device=self.device)
        spike_times = torch.full((M,), float("nan"), dtype=self.dtype, device=self.device)

        for sub in range(n_sub):
            t_sub_start = t_start + sub * sub_dt
            is_ref = ref > 0.0

            if has_soma_ap:
                g_syn_tot = g_syn_tot_base.clone()
                g_syn_e = g_syn_e_base.clone()
                g_syn_tot[:, self.soma_idx] = g_syn_tot[:, self.soma_idx] + soma_ap
                g_syn_e[:, self.soma_idx] = g_syn_e[:, self.soma_idx] + soma_ap * self.out_cfg.soma_ap_pulse_e_mV
            else:
                g_syn_tot = g_syn_tot_base
                g_syn_e = g_syn_e_base

            diag_vals = diag_base + g_syn_tot
            rhs = C_inv_dt.unsqueeze(0) * v + rhs_const + g_syn_e

            v_a = v[:, idx_a]
            arg = torch.clamp(
                (v_a - self.out_cfg.v_thresh_ais_mV) / self.out_cfg.delta_t_ais_mV,
                max=self.solver_cfg.adex_exp_clip_arg,
            )
            i_exp = self.g_L_out[idx_a] * self.out_cfg.delta_t_ais_mV * torch.exp(arg)
            i_adex_a = torch.where(is_ref, torch.zeros_like(i_exp), i_exp - w_a)
            rhs = rhs.clone()
            rhs[:, idx_a] = rhs[:, idx_a] + i_adex_a

            v_prev_a = v[:, idx_a]
            v_next = self._solve_star_schur(diag_vals, rhs, is_ref, self.out_cfg.v_reset_ais_mV)

            overshot = (~is_ref) & (v_next[:, idx_a] > self.out_cfg.v_peak_ais_mV)
            v_next_iso = self._solve_star_schur(diag_vals, rhs, overshot | is_ref, self.out_cfg.v_peak_ais_mV)
            v_a_clamped = torch.clamp(v_next[:, idx_a], max=self.out_cfg.v_peak_ais_mV + 50.0)
            v_next_iso = torch.cat([v_next_iso[:, :-1], v_a_clamped.unsqueeze(-1)], dim=1)
            v_next = torch.where(overshot.unsqueeze(-1), v_next_iso, v_next)

            v_a_mid = 0.5 * (v_prev_a + v_next[:, idx_a])
            w_inf = self.out_cfg.a_ais_nS * (v_a_mid - self.out_cfg.e_leak_mV)
            w_a = w_a * exp_w + w_inf * (1.0 - exp_w)

            ref = torch.clamp(ref - sub_dt, min=0.0)

            crossed = (~is_ref) & (v_next[:, idx_a] >= thresh_v)
            dv = torch.clamp(v_next[:, idx_a] - v_prev_a, min=1e-12)
            frac = torch.clamp((thresh_v - v_prev_a) / dv, 0.0, 1.0)
            t_exact = t_sub_start + frac * sub_dt
            first_spike = crossed & (~spiked)
            spike_times = torch.where(first_spike, t_exact, spike_times)
            spiked = spiked | crossed

            v_a_reset = torch.where(
                crossed, torch.full_like(v_next[:, idx_a], self.out_cfg.v_reset_ais_mV), v_next[:, idx_a]
            )
            v_next = torch.cat([v_next[:, :-1], v_a_reset.unsqueeze(-1)], dim=1)
            w_a = torch.where(crossed, w_a + self.out_cfg.b_ais_pA, w_a)
            ref = torch.where(crossed, torch.full_like(ref, self.out_cfg.t_ref_ms), ref)
            if has_soma_ap:
                soma_ap = torch.where(crossed, soma_ap + self.out_cfg.soma_ap_pulse_g_nS, soma_ap)

            v = v_next

        return v, w_a, ref, soma_ap, spiked, spike_times

    def _minimal_na_substep_loop(self, v, w_a, m_na, h_na, n_k, in_spike, g_syn_tot_base, g_syn_e_base, rhs_const, dt, n_sub, t_start):
        M = v.shape[0]
        sub_dt = dt / n_sub
        C_inv_dt = self.C_out / sub_dt
        exp_w = math.exp(-sub_dt / self.out_cfg.tau_w_ais_ms)
        idx_a = self.ais_idx
        diag_base = C_inv_dt.unsqueeze(0) + self.g_L_out.unsqueeze(0) + g_syn_tot_base
        spiked = torch.zeros((M,), dtype=torch.bool, device=self.device)
        spike_times = torch.full((M,), float("nan"), dtype=self.dtype, device=self.device)
        no_clamp = torch.zeros((M,), dtype=torch.bool, device=self.device)
        for sub in range(n_sub):
            t_sub_start = t_start + sub * sub_dt
            v_prev_a = v[:, idx_a]
            g_na = 900.0 * (m_na ** 3) * h_na
            g_k = 280.0 * (n_k ** 4)
            diag_vals = diag_base.clone()
            diag_vals[:, idx_a] = diag_vals[:, idx_a] + g_na + g_k
            rhs = C_inv_dt.unsqueeze(0) * v + rhs_const
            rhs[:, idx_a] = rhs[:, idx_a] + g_na * 55.0 + g_k * (-85.0) - w_a
            v_next = self._solve_star_schur(diag_vals, rhs, no_clamp, 0.0)
            v_a_new = v_next[:, idx_a]
            v_mid = 0.5 * (v_prev_a + v_a_new)
            m_inf, tau_m, h_inf, tau_h = _minimal_na_nav_kinetics(v_mid)
            n_inf, tau_n = _minimal_na_kv_kinetics(v_mid)
            m_na = m_inf + (m_na - m_inf) * torch.exp(-sub_dt / tau_m)
            h_na = h_inf + (h_na - h_inf) * torch.exp(-sub_dt / tau_h)
            n_k = n_inf + (n_k - n_inf) * torch.exp(-sub_dt / tau_n)
            w_inf = self.out_cfg.a_ais_nS * (v_mid - self.out_cfg.e_leak_mV)
            w_a = w_a * exp_w + w_inf * (1.0 - exp_w)
            crossed = (~in_spike) & (v_a_new >= -10.0)
            dv = v_a_new - v_prev_a
            safe_dv = torch.where(torch.abs(dv) > 1e-12, dv, torch.ones_like(dv))
            frac = torch.clamp((-10.0 - v_prev_a) / safe_dv, 0.0, 1.0)
            t_exact = t_sub_start + frac * sub_dt
            spike_times = torch.where(crossed & (~spiked), t_exact, spike_times)
            spiked = spiked | crossed
            w_a = torch.where(crossed, w_a + self.out_cfg.b_ais_pA, w_a)
            in_spike = (in_spike | crossed) & (~(in_spike & (v_a_new <= -35.0)))
            v = v_next
        return v, w_a, m_na, h_na, n_k, in_spike, spiked, spike_times

    def _decay_stdp(
        self, p: torch.Tensor, r: torch.Tensor, e: torch.Tensor, dt_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt_pos = torch.clamp(dt_t, min=0.0)
        p_out = p * torch.exp(-dt_pos / self.plast_cfg.tau_pre_ms)
        r_out = r * torch.exp(-dt_pos / self.plast_cfg.tau_post_ms)
        e_out = e * torch.exp(-dt_pos / self.plast_cfg.tau_e_ms)
        return p_out, r_out, e_out

    def _step_stdp_vectorized(
        self,
        t_start: float,
        t_end: float,
        has_pre: torch.Tensor,
        t_pre: torch.Tensor,
        has_post: torch.Tensor,
        t_post: torch.Tensor,
    ) -> None:
        """Exact chronological sub-step event processing for ThreeFactorSTDP on [B, E] without CPU syncs."""
        dt = t_end - t_start
        tol = 1e-12
        a_plus = self.plast_cfg.a_plus
        a_minus = self.plast_cfg.a_minus

        t_pre_c = torch.clamp(t_pre, min=t_start, max=t_end)
        t_post_c = torch.clamp(t_post, min=t_start, max=t_end)

        neither = (~has_pre) & (~has_post)
        pre_only = has_pre & (~has_post)
        post_only = (~has_pre) & has_post
        both = has_pre & has_post
        simul = both & (torch.abs(t_pre_c - t_post_c) <= tol)
        distinct = both & (~simul)

        # Case 0: neither -> pure decay across dt
        p0 = self.p * math.exp(-dt / self.plast_cfg.tau_pre_ms)
        r0 = self.r * math.exp(-dt / self.plast_cfg.tau_post_ms)
        e0 = self.e * math.exp(-dt / self.plast_cfg.tau_e_ms)

        # Case 1: single event (pre_only, post_only, or simultaneous)
        t_single = torch.where(
            pre_only,
            t_pre_c,
            torch.where(post_only, t_post_c, torch.minimum(t_pre_c, t_post_c)),
        )
        p1, r1, e1 = self._decay_stdp(self.p, self.r, self.e, t_single - t_start)
        p1_bef = p1
        r1_bef = r1
        e1 = torch.where(pre_only | simul, e1 - a_minus * r1_bef, e1)
        e1 = torch.where(post_only | simul, e1 + a_plus * p1_bef, e1)
        p1 = torch.where(pre_only | simul, p1 + 1.0, p1)
        r1 = torch.where(post_only | simul, r1 + 1.0, r1)
        p1, r1, e1 = self._decay_stdp(p1, r1, e1, t_end - t_single)

        # Case 2: both distinct (pre before post OR post before pre)
        pre_first = t_pre_c < t_post_c
        t1 = torch.where(pre_first, t_pre_c, t_post_c)
        t2 = torch.where(pre_first, t_post_c, t_pre_c)

        p2, r2, e2 = self._decay_stdp(self.p, self.r, self.e, t1 - t_start)
        # First event
        e2 = torch.where(pre_first, e2 - a_minus * r2, e2 + a_plus * p2)
        p2 = torch.where(pre_first, p2 + 1.0, p2)
        r2 = torch.where(pre_first, r2, r2 + 1.0)
        # Decay between events
        p2, r2, e2 = self._decay_stdp(p2, r2, e2, t2 - t1)
        # Second event
        e2 = torch.where(pre_first, e2 + a_plus * p2, e2 - a_minus * r2)
        p2 = torch.where(pre_first, p2, p2 + 1.0)
        r2 = torch.where(pre_first, r2 + 1.0, r2)
        # Remaining decay to t_end
        p2, r2, e2 = self._decay_stdp(p2, r2, e2, t_end - t2)

        self.p = torch.where(neither, p0, torch.where(distinct, p2, p1))
        self.r = torch.where(neither, r0, torch.where(distinct, r2, r1))
        self.e = torch.where(neither, e0, torch.where(distinct, e2, e1))

    def run_trial_batch(
        self,
        examples: Sequence[TrialExample],
        *,
        learn: Union[bool, Sequence[bool]] = False,
        freeze_shared: Union[bool, Sequence[bool]] = False,
        use_oracle_context: Union[bool, Sequence[bool]] = True,
        record_traces: bool = False,
        record_full_diagnostics: bool = False,
    ) -> List[Dict[str, Any]]:
        """Run one spike-train trial per batch member in lockstep on float64 tensors."""
        if len(examples) != self.B:
            raise ValueError(f"Expected {self.B} examples, got {len(examples)}")

        B = self.B
        dev, td = self.device, self.dtype
        T = examples[0].spikes.shape[0]
        mid = T // 2
        dt = DT_MS

        learn_flags = [bool(learn)] * B if isinstance(learn, bool) else [bool(x) for x in learn]
        freeze_flags = [bool(freeze_shared)] * B if isinstance(freeze_shared, bool) else [bool(x) for x in freeze_shared]
        oracle_flags = (
            [bool(use_oracle_context)] * B
            if isinstance(use_oracle_context, bool)
            else [bool(x) for x in use_oracle_context]
        )
        any_stdp_track = any(lf and (not ff) for lf, ff in zip(learn_flags, freeze_flags))

        self.reset_trial_state()

        pre_c_vecs: Optional[np.ndarray] = None
        pre_c_preds: Optional[List[int]] = None
        if self.ctx_routing_logits is not None or self.w_ctx is not None:
            pre_c_vecs = np.zeros((B, self.num_contexts), dtype=np.float64)
            pre_c_preds = []
            for b in range(B):
                ex_b = examples[b]
                octx = ex_b.context_id if (oracle_flags[b] and ex_b.context_id >= 0) else None
                cv, cp = self._infer_context_member(b, ex_b.spikes, oracle_context=octx)
                pre_c_vecs[b] = cv
                pre_c_preds.append(cp)

        if self.w_slow is not None:
            w_min = float(self.plast_cfg.w_min) if self.plast_cfg is not None else 0.0
            w_max = float(self.plast_cfg.w_max) if self.plast_cfg is not None else 2.0
            w_base_np = self.w_slow.copy()
            if self.w_fast is not None:
                w_base_np = w_base_np + self.w_fast
            if self.w_ctx is not None and pre_c_vecs is not None:
                eff_c = pre_c_vecs
                if self.cfg.context_entropy_gate and self.num_contexts > 1:
                    cp = np.clip(pre_c_vecs, 1e-12, 1.0)
                    ent = -np.sum(cp * np.log(cp), axis=1, keepdims=True)
                    conf = np.clip(1.0 - ent / math.log(float(self.num_contexts)), 0.0, 1.0)
                    eff_c = pre_c_vecs * conf
                w_base_np = w_base_np + np.einsum("bm,bme->be", eff_c, self.w_ctx)
            w_base_np = np.clip(w_base_np, w_min, w_max)
            w_base_t = torch.tensor(w_base_np, dtype=td, device=dev)
        else:
            w_base_t = self.w

        # Effective weights for learned routing (saved_w restored after trial)
        if self.routing_logits is not None:
            route_p = self.routing_distribution(pre_c_vecs)  # [B, 4, K]
            gain_np = self.K * route_p[:, self._edge_pre_ch_np, self._edge_dend_idx_np]  # [B, E]
            gain_t = torch.tensor(gain_np, dtype=td, device=dev)
            w_eff = w_base_t * gain_t
        else:
            w_eff = w_base_t

        # Permute each member's input spikes according to its own channel_perm and transfer ONCE to device
        sp_perm_np = np.zeros((B, T, NUM_CHANNELS), dtype=np.float64)
        for b, ex in enumerate(examples):
            # Scalar injects channel ch into input neuron channel_perm[ch]
            for ch in range(NUM_CHANNELS):
                sp_perm_np[b, :, self.channel_perms[b, ch]] = (ex.spikes[:, ch] > 0.5).astype(np.float64)
        i_ext_seq = torch.tensor(sp_perm_np * self.input_current_pA, dtype=td, device=dev)  # [B, T, 4]

        # Precompute scalar constants for time loop
        exp_d_syn = math.exp(-dt / self.syn_cfg.tau_decay_ms)
        has_rise = self.syn_cfg.tau_rise_ms > 0.0
        exp_r_syn = math.exp(-dt / self.syn_cfg.tau_rise_ms) if has_rise else 1.0
        g_bar = self.syn_cfg.g_bar_nS
        biexp_norm = self._biexp_norm
        has_nmda = self._has_nmda
        has_nmda_rise = has_nmda and (self.syn_cfg.tau_rise_nmda_ms > 0.0)
        exp_dn_syn = math.exp(-dt / self.syn_cfg.tau_decay_nmda_ms) if has_nmda else 1.0
        exp_rn_syn = math.exp(-dt / self.syn_cfg.tau_rise_nmda_ms) if has_nmda_rise else 1.0
        biexp_norm_nmda = self._biexp_norm_nmda
        g_bar_nmda = self.syn_cfg.g_bar_nmda_nS
        is_minimal_na = self._is_minimal_na
        n_sub_mna = int(self.out_cfg.minimal_na_substeps)

        c_in_dt = self.in_cfg.c_soma_pF / dt
        diag_in = c_in_dt + self.in_cfg.g_leak_soma_nS
        gl_el_in = self.in_cfg.g_leak_soma_nS * self.in_cfg.e_leak_mV
        v_reset_in = self.in_cfg.v_reset_ais_mV
        v_thresh_in = self.in_cfg.v_thresh_ais_mV
        t_ref_in = self.in_cfg.t_ref_ms

        has_soma_ap = self.out_cfg.soma_ap_pulse_g_nS > 0.0
        exp_soma_ap = math.exp(-dt / self.out_cfg.soma_ap_pulse_tau_ms) if has_soma_ap else 1.0
        near_thresh_v = self.out_cfg.v_thresh_ais_mV - 6.0 * self.out_cfg.delta_t_ais_mV
        n_sub_adex = int(self.solver_cfg.adex_substeps)

        U_stp = self.syn_cfg.u_baseline
        fac_en = self.syn_cfg.facilitation_enabled
        tau_f = self.syn_cfg.tau_f_ms
        tau_d_stp = self.syn_cfg.tau_d_ms
        delay_ms = self.syn_cfg.delay_ms

        # Running trial accumulators on device
        c_early = torch.zeros((B, self.num_out), dtype=td, device=dev)
        c_late = torch.zeros((B, self.num_out), dtype=td, device=dev)
        v_s_max = torch.full((B, self.num_out), -1e9, dtype=td, device=dev)
        v_d_max = torch.full((B, self.num_out, self.K), -1e9, dtype=td, device=dev)
        need_temp = self.cfg.temporal_feature_mode != "peak_only"
        split35 = int(round(35.0 / DT_MS))
        t_peak_d = torch.zeros((B, self.num_out, self.K), dtype=td, device=dev) if need_temp else None
        dur_m55_d = torch.zeros((B, self.num_out, self.K), dtype=td, device=dev) if need_temp else None
        integ_d = torch.zeros((B, self.num_out, self.K), dtype=td, device=dev) if need_temp else None
        vd_early_d = torch.full((B, self.num_out, self.K), -1e9, dtype=td, device=dev) if need_temp else None
        vd_late_d = torch.full((B, self.num_out, self.K), -1e9, dtype=td, device=dev) if need_temp else None
        need_q4 = self.cfg.temporal_feature_mode == "four_window_dend"
        q4_len = max(1, T // 4)
        vd_q4_d = torch.full((B, self.num_out, 4, self.K), -1e9, dtype=td, device=dev) if need_q4 else None
        p_peak = torch.zeros((B, self.E), dtype=td, device=dev)

        if record_traces:
            tr_v_out = torch.empty((T, B, self.num_out, self.n_comp_out), dtype=td, device=dev)
            tr_spk_out = torch.empty((T, B, self.num_out), dtype=torch.bool, device=dev)
            tr_spkt_out = torch.empty((T, B, self.num_out), dtype=td, device=dev)
            tr_e = torch.empty((T, B, self.E), dtype=td, device=dev)
            tr_u = torch.empty((T, B, self.E), dtype=td, device=dev)
            tr_x = torch.empty((T, B, self.E), dtype=td, device=dev)
        if record_full_diagnostics:
            tr_g_ampa = torch.empty((T, B, self.num_out, self.K), dtype=td, device=dev)
            tr_g_nmda = torch.empty((T, B, self.num_out, self.K), dtype=td, device=dev)

        for t_idx in range(T):
            t_cur = self.t_ms
            t_next = t_cur + dt

            # --- STEP 1: Advance all E synapses across (t_cur, t_next] ---
            self.s_decay = self.s_decay * exp_d_syn
            self.sw_decay = self.sw_decay * exp_d_syn
            if has_rise:
                self.s_rise = self.s_rise * exp_r_syn
                self.sw_rise = self.sw_rise * exp_r_syn
            if has_nmda:
                self.sw_nmda_decay = self.sw_nmda_decay * exp_dn_syn
                if has_nmda_rise:
                    self.sw_nmda_rise = self.sw_nmda_rise * exp_rn_syn

            due = self.q_valid & (self.q_t_arr <= t_next + 1e-12)  # [B, E, Q]
            rem = torch.clamp(t_next - self.q_t_arr, min=0.0)
            fd = torch.exp(-rem / self.syn_cfg.tau_decay_ms)
            self.s_decay = self.s_decay + torch.where(due, self.q_rel * fd, 0.0).sum(dim=-1)
            self.sw_decay = self.sw_decay + torch.where(due, self.q_rel * self.q_wcap * fd, 0.0).sum(dim=-1)
            if has_rise:
                fr = torch.exp(-rem / self.syn_cfg.tau_rise_ms)
                self.s_rise = self.s_rise + torch.where(due, self.q_rel * fr, 0.0).sum(dim=-1)
                self.sw_rise = self.sw_rise + torch.where(due, self.q_rel * self.q_wcap * fr, 0.0).sum(dim=-1)
            if has_nmda:
                fd_n = torch.exp(-rem / self.syn_cfg.tau_decay_nmda_ms)
                self.sw_nmda_decay = self.sw_nmda_decay + torch.where(due, self.q_rel * self.q_wcap * fd_n, 0.0).sum(dim=-1)
                if has_nmda_rise:
                    fr_n = torch.exp(-rem / self.syn_cfg.tau_rise_nmda_ms)
                    self.sw_nmda_rise = self.sw_nmda_rise + torch.where(due, self.q_rel * self.q_wcap * fr_n, 0.0).sum(dim=-1)

            has_pre_arr = due.any(dim=-1)  # [B, E]
            t_pre_arr = torch.where(due, self.q_t_arr, 0.0).sum(dim=-1)  # [B, E]
            self.q_valid = self.q_valid & (~due)

            sw_eff = biexp_norm * (self.sw_decay - self.sw_rise) if has_rise else self.sw_decay
            g_edge = g_bar * sw_eff  # [B, E]
            g_ampa_out = torch.matmul(g_edge, self._edge_to_out_comp).view(B * self.num_out, self.n_comp_out)
            if has_nmda:
                sw_n_eff = biexp_norm_nmda * (self.sw_nmda_decay - self.sw_nmda_rise) if has_nmda_rise else self.sw_nmda_decay
                g_nmda_raw_out = torch.matmul(g_bar_nmda * sw_n_eff, self._edge_to_out_comp).view(B * self.num_out, self.n_comp_out)

            # --- STEP 2a: Step all 4 input LIF neurons [B, 4] ---
            is_ref_in = self.ref_in > 0.0
            v_prev_in = self.v_in
            rhs_in = c_in_dt * self.v_in + gl_el_in + i_ext_seq[:, t_idx, :]
            v_next_in = torch.where(is_ref_in, torch.full_like(self.v_in, v_reset_in), rhs_in / diag_in)
            self.ref_in = torch.clamp(self.ref_in - dt, min=0.0)
            crossed_in = (~is_ref_in) & (v_next_in >= v_thresh_in)
            dv_in = torch.clamp(v_next_in - v_prev_in, min=1e-12)
            frac_in = torch.clamp((v_thresh_in - v_prev_in) / dv_in, 0.0, 1.0)
            t_emit_in = torch.where(crossed_in, t_cur + frac_in * dt, torch.full_like(self.v_in, float("nan")))
            self.v_in = torch.where(crossed_in, torch.full_like(v_next_in, v_reset_in), v_next_in)
            self.ref_in = torch.where(crossed_in, torch.full_like(self.ref_in, t_ref_in), self.ref_in)

            # --- STEP 2b: Step all output AdEx neurons [B * num_out, n_comp_out] ---
            v_flat = self.v_out.view(B * self.num_out, self.n_comp_out)
            w_a_flat = self.w_a_out.view(B * self.num_out)
            ref_flat = self.ref_out.view(B * self.num_out)
            sap_flat = self.soma_ap_g.view(B * self.num_out)

            if has_soma_ap:
                sap_flat = sap_flat * exp_soma_ap

            if self.out_cfg.dendritic_mode != "linear":
                i_act = torch.zeros_like(v_flat)
                if dcaap_has_kinetics(self.out_cfg):
                    ia, dm, dh, dr, dref = dcaap_kinetic_step(
                        v_flat[:, : self.K],
                        self.dcaap_m.view(B * self.num_out, self.K),
                        self.dcaap_h.view(B * self.num_out, self.K),
                        self.dcaap_r.view(B * self.num_out, self.K),
                        self.dcaap_ref.view(B * self.num_out, self.K),
                        self.out_cfg,
                        dt,
                    )
                    self.dcaap_m = dm.view(B, self.num_out, self.K)
                    self.dcaap_h = dh.view(B, self.num_out, self.K)
                    self.dcaap_r = dr.view(B, self.num_out, self.K)
                    self.dcaap_ref = dref.view(B, self.num_out, self.K)
                    i_act[:, : self.K] = ia
                else:
                    i_act[:, : self.K] = dendritic_active_current(v_flat[:, : self.K], self.out_cfg)
                rhs_const = self.g_L_E_L_out.unsqueeze(0) - i_act
            else:
                rhs_const = self.g_L_E_L_out.unsqueeze(0)

            if has_nmda:
                g_nmda_eff = g_nmda_raw_out * nmda_mg_block(v_flat, self.out_cfg.mg_mM)
                g_syn_tot_base = g_ampa_out + g_nmda_eff
                g_syn_e_base = g_ampa_out * self.out_cfg.e_ampa_mV + g_nmda_eff * self.out_cfg.e_nmda_mV
            else:
                g_syn_tot_base = g_ampa_out
                g_syn_e_base = g_ampa_out * self.out_cfg.e_ampa_mV

            if is_minimal_na:
                v_m, w_m, m_m, h_m, n_m, isp_m, spk_m, spkt_m = self._minimal_na_substep_loop(
                    v_flat, w_a_flat,
                    self.m_na_out.view(B * self.num_out),
                    self.h_na_out.view(B * self.num_out),
                    self.n_k_out.view(B * self.num_out),
                    self.in_spike_out.view(B * self.num_out),
                    g_syn_tot_base, g_syn_e_base, rhs_const, dt, n_sub_mna, t_cur,
                )
                self.v_out = v_m.view(B, self.num_out, self.n_comp_out)
                self.w_a_out = w_m.view(B, self.num_out)
                self.m_na_out = m_m.view(B, self.num_out)
                self.h_na_out = h_m.view(B, self.num_out)
                self.n_k_out = n_m.view(B, self.num_out)
                self.in_spike_out = isp_m.view(B, self.num_out)
                spiked_out = spk_m.view(B, self.num_out)
                spike_t_out = spkt_m.view(B, self.num_out)
            else:
                near_thresh = v_flat[:, self.ais_idx] > near_thresh_v
                v1, w1, r1, sap1, spk1, spkt1 = self._adex_substep_loop(
                    v_flat, w_a_flat, ref_flat, sap_flat, g_syn_tot_base, g_syn_e_base, rhs_const,
                    dt, 1, t_cur, has_soma_ap,
                )
                v4, w4, r4, sap4, spk4, spkt4 = self._adex_substep_loop(
                    v_flat, w_a_flat, ref_flat, sap_flat, g_syn_tot_base, g_syn_e_base, rhs_const,
                    dt, n_sub_adex, t_cur, has_soma_ap,
                )
                nt_2d = near_thresh.unsqueeze(-1)
                self.v_out = torch.where(nt_2d, v4, v1).view(B, self.num_out, self.n_comp_out)
                self.w_a_out = torch.where(near_thresh, w4, w1).view(B, self.num_out)
                self.ref_out = torch.where(near_thresh, r4, r1).view(B, self.num_out)
                self.soma_ap_g = torch.where(near_thresh, sap4, sap1).view(B, self.num_out)
                spiked_out = torch.where(near_thresh, spk4, spk1).view(B, self.num_out)
                spike_t_out = torch.where(near_thresh, spkt4, spkt1).view(B, self.num_out)

            # Update running trial statistics on device
            spk_f = spiked_out.to(td)
            if t_idx < mid:
                c_early = c_early + spk_f
            else:
                c_late = c_late + spk_f
            v_s_max = torch.maximum(v_s_max, self.v_out[:, :, self.soma_idx])
            vd_cur = self.v_out[:, :, : self.K]
            if need_temp:
                better = vd_cur > v_d_max
                t_peak_d = torch.where(better, torch.full_like(t_peak_d, float(t_idx) * DT_MS), t_peak_d)
                dur_m55_d = dur_m55_d + (vd_cur > -55.0).to(td) * DT_MS
                integ_d = integ_d + torch.clamp(vd_cur + 71.0, min=0.0) * (DT_MS / 1000.0)
                if t_idx < split35:
                    vd_early_d = torch.maximum(vd_early_d, vd_cur)
                else:
                    vd_late_d = torch.maximum(vd_late_d, vd_cur)
                if need_q4:
                    qi = min(3, t_idx // q4_len)
                    vd_q4_d[:, :, qi, :] = torch.maximum(vd_q4_d[:, :, qi, :], vd_cur)
            v_d_max = torch.maximum(v_d_max, vd_cur)

            # --- STEP 3a: Presynaptic STP release & delayed enqueue ---
            pre_spiked = crossed_in[:, self.edge_pre_ch]  # [B, E]
            t_pre_emit = t_emit_in[:, self.edge_pre_ch]  # [B, E]
            t_sp = torch.where(pre_spiked, t_pre_emit, self.last_stp_t_ms)
            dt_e = torch.clamp(t_sp - self.last_stp_t_ms, min=0.0)
            if fac_en:
                u_val = U_stp + (self.u - U_stp) * torch.exp(-dt_e / tau_f)
                u_plus = torch.clamp(u_val + U_stp * (1.0 - u_val), 0.0, 1.0)
            else:
                u_plus = torch.full_like(self.u, U_stp)
            x_val = 1.0 - (1.0 - self.x) * torch.exp(-dt_e / tau_d_stp)
            q_rel = u_plus * x_val
            x_plus = torch.clamp(x_val - q_rel, 0.0, 1.0)

            self.u = torch.where(pre_spiked, u_plus, self.u)
            self.x = torch.where(pre_spiked, x_plus, self.x)
            self.last_stp_t_ms = torch.where(pre_spiked, t_sp, self.last_stp_t_ms)

            slot = t_idx % self.Q
            self.q_valid[:, :, slot] = pre_spiked
            self.q_t_arr[:, :, slot] = t_sp + delay_ms
            self.q_rel[:, :, slot] = q_rel
            self.q_wcap[:, :, slot] = w_eff

            # --- STEP 3b: Vectorized ThreeFactorSTDP ---
            post_spiked = spiked_out[:, self.edge_post_out]  # [B, E]
            t_post_ev = spike_t_out[:, self.edge_post_out]  # [B, E]
            self._step_stdp_vectorized(t_cur, t_next, has_pre_arr, t_pre_arr, post_spiked, t_post_ev)
            if any_stdp_track:
                p_peak = torch.maximum(p_peak, self.p)

            if record_traces:
                tr_v_out[t_idx] = self.v_out
                tr_spk_out[t_idx] = spiked_out
                tr_spkt_out[t_idx] = spike_t_out
                tr_e[t_idx] = self.e
                tr_u[t_idx] = self.u
                tr_x[t_idx] = self.x
            if record_full_diagnostics:
                tr_g_ampa[t_idx] = g_ampa_out.view(B, self.num_out, self.n_comp_out)[:, :, : self.K]
                if has_nmda:
                    tr_g_nmda[t_idx] = g_nmda_eff.view(B, self.num_out, self.n_comp_out)[:, :, : self.K]
                else:
                    tr_g_nmda[t_idx].zero_()

            self.t_ms = t_next

        # Single device->host transfer for the entire batch
        early_np = c_early.detach().cpu().numpy()
        late_np = c_late.detach().cpu().numpy()
        counts_np = early_np + late_np
        v_s_max_np = v_s_max.detach().cpu().numpy()
        v_d_max_np = v_d_max.detach().cpu().numpy()
        t_peak_np = t_peak_d.detach().cpu().numpy() if need_temp else None
        dur_m55_np = dur_m55_d.detach().cpu().numpy() if need_temp else None
        integ_np = integ_d.detach().cpu().numpy() if need_temp else None
        vd_early_np = vd_early_d.detach().cpu().numpy() if need_temp else None
        vd_late_np = vd_late_d.detach().cpu().numpy() if need_temp else None
        vd_q4_np = vd_q4_d.detach().cpu().numpy() if need_q4 else None
        e_np = self.e.detach().cpu().numpy()
        p_peak_np = p_peak.detach().cpu().numpy()
        w_np = self.w.detach().cpu().numpy()

        results: List[Dict[str, Any]] = []
        p_cfg = self._core_plasticity_cfg
        v_th_post = float(self.out_cfg.v_thresh_ais_mV)
        w_updated = False

        for b in range(B):
            ex = examples[b]
            if pre_c_vecs is not None and pre_c_preds is not None:
                c_vec, c_pred = pre_c_vecs[b], pre_c_preds[b]
            else:
                oracle_ctx = ex.context_id if (oracle_flags[b] and ex.context_id >= 0) else None
                c_vec, c_pred = self._infer_context_member(b, ex.spikes, oracle_context=oracle_ctx)

            feat: Optional[np.ndarray] = None
            logits: Optional[np.ndarray] = None
            probs: Optional[np.ndarray] = None
            if self.cfg.readout_mode == "H0_spike_count":
                if counts_np[b, 0] == counts_np[b, 1]:
                    pred = 0 if v_s_max_np[b, 0] >= v_s_max_np[b, 1] else 1
                else:
                    pred = int(np.argmax(counts_np[b, :2]))
            elif self.cfg.readout_mode == "H1_branch_tiebreak":
                if counts_np[b, 0] == counts_np[b, 1]:
                    comb0 = 0.5 * v_s_max_np[b, 0] + 0.5 * float(np.max(v_d_max_np[b, 0]))
                    comb1 = 0.5 * v_s_max_np[b, 1] + 0.5 * float(np.max(v_d_max_np[b, 1]))
                    pred = 0 if comb0 >= comb1 else 1
                else:
                    pred = int(np.argmax(counts_np[b, :2]))
            elif self.cfg.readout_mode in ("H3_shared_linear", "H3_branch_concat"):
                raw_feat = self._build_readout_features_member(
                    counts_np[b], early_np[b], late_np[b], v_s_max_np[b], v_d_max_np[b],
                    t_peak_dend=t_peak_np[b] if need_temp else None,
                    dur_m55=dur_m55_np[b] if need_temp else None,
                    integ_dend=integ_np[b] if need_temp else None,
                    v_dend_early=vd_early_np[b] if need_temp else None,
                    v_dend_late=vd_late_np[b] if need_temp else None,
                    v_dend_q4=vd_q4_np[b] if need_q4 else None,
                )
                feat = self._transform_readout_features_member(b, raw_feat, learn=learn_flags[b])
                logits = self.ro_W[b] @ feat + self.ro_b[b]
                z = logits - np.max(logits)
                ev = np.exp(z)
                probs = ev / np.sum(ev)
                pred = int(np.argmax(logits))
            elif self.cfg.readout_mode == "H3_branch_specific":
                raw_feat = self._build_readout_features_member(
                    counts_np[b], early_np[b], late_np[b], v_s_max_np[b], v_d_max_np[b],
                    t_peak_dend=t_peak_np[b] if need_temp else None,
                    dur_m55=dur_m55_np[b] if need_temp else None,
                    integ_dend=integ_np[b] if need_temp else None,
                    v_dend_early=vd_early_np[b] if need_temp else None,
                    v_dend_late=vd_late_np[b] if need_temp else None,
                    v_dend_q4=vd_q4_np[b] if need_q4 else None,
                )
                feat = self._transform_readout_features_member(b, raw_feat, learn=learn_flags[b])
                logits = np.zeros((2,), dtype=np.float64)
                for m in range(self.num_contexts):
                    logits += c_vec[m] * (self.ro_W[b, m] @ feat + self.ro_b[b, m])
                z = logits - np.max(logits)
                ev = np.exp(z)
                probs = ev / np.sum(ev)
                pred = int(np.argmax(logits))
            else:
                raise ValueError(f"Unknown readout mode: {self.cfg.readout_mode}")

            if learn_flags[b]:
                y = int(ex.label)
                if ex.context_id >= 0:
                    self._update_context_prototype_member(b, ex.spikes, ex.context_id)

                # 1) A5 STDP synaptic update
                if (not freeze_flags[b]) and p_cfg.a5_enabled:
                    for ei in range(self.E):
                        if not self._edge_plastic_np[ei]:
                            continue
                        ui = int(self._edge_post_out_np[ei])
                        if ui == y:
                            delta = 1.0 if pred != y else 0.25
                        else:
                            delta = -1.0 if (counts_np[b, ui] > 0 or pred != y) else -0.15
                        w_old = float(w_np[b, ei])
                        e_eff = float(e_np[b, ei])
                        if p_cfg.subthreshold_eligibility and counts_np[b, ui] == 0 and delta > 0.0:
                            dep_frac = max(
                                0.0,
                                min(1.0, (float(v_s_max_np[b, ui]) - p_cfg.v_rest_mV) / max(1.0, v_th_post - p_cfg.v_rest_mV)),
                            )
                            e_eff = p_cfg.subthreshold_scale * float(p_peak_np[b, ei]) * dep_frac
                        e_eff = max(-p_cfg.e_clip, min(p_cfg.e_clip, e_eff))
                        dw = p_cfg.eta_eff * delta * e_eff
                        if self.w_slow is None:
                            w_np[b, ei] = max(p_cfg.w_min, min(p_cfg.w_max, w_old + dw))
                        else:
                            if self.w_tag is not None and (not self.w_consolidated[b]) and pred == y:
                                self.w_tag[b, ei] += dw * dw
                            if not self.w_consolidated[b]:
                                self.w_slow[b, ei] = max(p_cfg.w_min, min(p_cfg.w_max, float(self.w_slow[b, ei]) + dw))
                                w_np[b, ei] = float(self.w_slow[b, ei])
                            else:
                                omega_e = float(self.w_omega[b, ei]) if self.w_omega is not None else 0.0
                                anch_e = float(self.w_anchor[b, ei]) if self.w_anchor is not None else float(self.w_slow[b, ei])
                                delay_n = int(self.cfg.weight_cons_delay_trials)
                                ramp = 1.0 if delay_n <= 0 else min(1.0, float(self._w_post_cons_trials[b]) / float(delay_n))
                                split = float(self.cfg.weight_fast_split)
                                damp = 1.0 - ramp * float(self.cfg.weight_cons_damp) * omega_e
                                restore = ramp * float(self.cfg.weight_cons_lambda) * omega_e * (float(self.w_slow[b, ei]) - anch_e)
                                if self.cfg.weight_shared_knowledge_mode:
                                    shared_frac = 1.0 - omega_e * split
                                    dw_slow = damp * shared_frac * dw - restore
                                    fast_gain = omega_e * ((1.0 - damp * shared_frac) if self.cfg.weight_ctx_full_plasticity else split)
                                else:
                                    dw_slow = damp * (1.0 - split) * dw - restore
                                    fast_gain = (1.0 - damp * (1.0 - split)) if self.cfg.weight_ctx_full_plasticity else split
                                self.w_slow[b, ei] = max(p_cfg.w_min, min(p_cfg.w_max, float(self.w_slow[b, ei]) + dw_slow))
                                fclip = float(self.cfg.weight_fast_clip)
                                if self.w_fast is not None:
                                    dec = 1.0 - float(self.cfg.weight_fast_decay)
                                    self.w_fast[b, ei] = max(-fclip, min(fclip, dec * float(self.w_fast[b, ei]) + fast_gain * dw))
                                    w_np[b, ei] = max(p_cfg.w_min, min(p_cfg.w_max, float(self.w_slow[b, ei]) + float(self.w_fast[b, ei])))
                                elif self.w_ctx is not None:
                                    for m in range(self.num_contexts):
                                        cm = float(c_vec[m])
                                        if cm > 1e-6:
                                            self.w_ctx[b, m, ei] = max(-fclip, min(fclip, float(self.w_ctx[b, m, ei]) + cm * fast_gain * dw))
                                    w_np[b, ei] = float(self.w_slow[b, ei])
                                else:
                                    w_np[b, ei] = float(self.w_slow[b, ei])
                    if self.w_slow is not None and self.w_consolidated[b]:
                        self._w_post_cons_trials[b] += 1
                    w_updated = True

                # 2) Online readout update (H3_*)
                if feat is not None and probs is not None and self.ro_W is not None and self.ro_b is not None:
                    y_oh = np.zeros((2,), dtype=np.float64)
                    y_oh[y] = 1.0
                    err = probs - y_oh
                    lr = self.cfg.lr_readout
                    if self.cfg.readout_scale:
                        lr = lr / (1.0 + float(np.dot(feat, feat)) / max(1.0, float(len(feat))))
                    l2 = self.cfg.l2_readout
                    bl2 = self.cfg.readout_bias_l2
                    if self.cfg.readout_mode == "H3_branch_specific":
                        for m in range(self.num_contexts):
                            cm = float(c_vec[m])
                            if cm > 1e-6:
                                self.ro_W[b, m] -= lr * (cm * np.outer(err, feat) + l2 * self.ro_W[b, m])
                                self.ro_b[b, m] -= lr * (cm * err + bl2 * self.ro_b[b, m])
                        np.clip(self.ro_W[b], -5.0, 5.0, out=self.ro_W[b])
                        np.clip(self.ro_b[b], -5.0, 5.0, out=self.ro_b[b])
                    else:
                        self.ro_W[b] -= lr * (np.outer(err, feat) + l2 * self.ro_W[b])
                        self.ro_b[b] -= lr * (err + bl2 * self.ro_b[b])
                        np.clip(self.ro_W[b], -5.0, 5.0, out=self.ro_W[b])
                        np.clip(self.ro_b[b], -5.0, 5.0, out=self.ro_b[b])

                # 3) Online task-agnostic learned routing update (Q8 / WP3)
                staged_frozen = (
                    int(self.cfg.routing_freeze_first_n_trials) > 0
                    and int(self._routing_phase_trials[b]) < int(self.cfg.routing_freeze_first_n_trials)
                )
                self._routing_phase_trials[b] += 1
                if self.routing_logits is not None and (not freeze_flags[b]) and (not staged_frozen):
                    reward = 1.0 if pred == y else -1.0
                    ch_act = ex.spikes.sum(axis=0)
                    ch_act = ch_act / max(1.0, float(np.max(ch_act)))
                    branch_raw = np.mean((v_d_max_np[b] + 70.0) / 30.0, axis=0)
                    branch_c = branch_raw - float(np.mean(branch_raw))
                    rmode = self.cfg.routing_grad_mode
                    if rmode == "default":
                        grad = np.outer(ch_act, branch_c)
                        self.routing_logits[b] += self.cfg.lr_routing * reward * grad - 1e-3 * self.routing_logits[b]
                    elif rmode == "input_dependent":
                        b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                        grad = np.outer(ch_act, b_z)
                        self.routing_logits[b] += self.cfg.lr_routing * reward * grad - 1e-3 * self.routing_logits[b]
                    elif rmode == "competitive_wta":
                        b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                        eb = np.exp((b_z - np.max(b_z)) / 0.5)
                        wta = eb / np.sum(eb) - (1.0 / self.K)
                        grad = np.outer(ch_act, wta)
                        self.routing_logits[b] += self.cfg.lr_routing * reward * grad - 1e-3 * self.routing_logits[b]
                    elif rmode == "corr_hebbian":
                        rp = self.routing_distribution()[b]
                        b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                        grad = np.outer(ch_act, b_z) * rp
                        grad = grad - np.mean(grad, axis=0, keepdims=True)
                        self.routing_logits[b] += self.cfg.lr_routing * grad - 1e-3 * self.routing_logits[b]
                    elif rmode == "combined":
                        b_z = branch_c / (float(np.std(branch_c)) + 1e-3)
                        eb = np.exp((b_z - np.max(b_z)) / 0.5)
                        wta = eb / np.sum(eb) - (1.0 / self.K)
                        ch_c = ch_act - float(np.mean(ch_act))
                        grad = np.outer(ch_c, wta)
                        grad = grad - np.mean(grad, axis=0, keepdims=True)
                        r_eff = 1.0 if pred == y else -0.25
                        raw_step = self.cfg.lr_routing * (0.5 * grad + 0.5 * r_eff * np.outer(ch_act, wta))
                        if self.ctx_routing_logits is None and self.cfg.routing_consolidation_mode == "none":
                            self.routing_logits[b] += raw_step - 2e-3 * self.routing_logits[b]
                        else:
                            if self.routing_importance is not None and (not bool(self.routing_consolidated[b])) and pred == y:
                                self.routing_importance[b] += raw_step * raw_step
                            split = float(self.cfg.routing_ctx_split) if self.ctx_routing_logits is not None else 0.0
                            shared_step = (1.0 - split) * raw_step
                            if bool(self.routing_consolidated[b]) and self.routing_omega is not None and self.routing_anchor is not None:
                                damp = 1.0 - float(self.cfg.routing_cons_damp) * self.routing_omega[b]
                                restore = float(self.cfg.routing_cons_lambda) * self.routing_omega[b] * (
                                    self.routing_logits[b] - self.routing_anchor[b]
                                )
                                self.routing_logits[b] += damp * shared_step - restore - 2e-3 * self.routing_logits[b]
                            else:
                                self.routing_logits[b] += shared_step - 2e-3 * self.routing_logits[b]
                            if self.ctx_routing_logits is not None:
                                for m in range(self.num_contexts):
                                    cm = float(c_vec[m])
                                    if cm > 1e-6:
                                        c_step = cm * split * raw_step
                                        if bool(self.routing_consolidated[b]) and self.routing_omega is not None and self.ctx_routing_anchor is not None:
                                            c_restore = float(self.cfg.routing_cons_lambda) * self.routing_omega[b] * (
                                                self.ctx_routing_logits[b, m] - self.ctx_routing_anchor[b, m]
                                            )
                                            self.ctx_routing_logits[b, m] += c_step - c_restore - 2e-3 * self.ctx_routing_logits[b, m]
                                        else:
                                            self.ctx_routing_logits[b, m] += c_step - 2e-3 * self.ctx_routing_logits[b, m]
                                np.clip(self.ctx_routing_logits[b], -3.0, 3.0, out=self.ctx_routing_logits[b])
                    np.clip(self.routing_logits[b], -3.0, 3.0, out=self.routing_logits[b])

            rec: Dict[str, Any] = {
                "pred": pred,
                "correct": int(pred == ex.label),
                "context_pred": c_pred,
                "context_state": c_vec.tolist(),
            }
            if record_traces:
                rec["traces"] = {
                    "v_out": tr_v_out[:, b].detach().cpu().numpy(),
                    "spk_out": tr_spk_out[:, b].detach().cpu().numpy(),
                    "spkt_out": tr_spkt_out[:, b].detach().cpu().numpy(),
                    "e": tr_e[:, b].detach().cpu().numpy(),
                    "u": tr_u[:, b].detach().cpu().numpy(),
                    "x": tr_x[:, b].detach().cpu().numpy(),
                }
            if record_full_diagnostics:
                rec["diagnostics"] = {
                    "g_ampa_dend": tr_g_ampa[:, b].detach().cpu().numpy(),
                    "g_nmda_dend": tr_g_nmda[:, b].detach().cpu().numpy(),
                    "readout_feat": None if feat is None else feat.copy(),
                    "readout_logits": None if logits is None else logits.copy(),
                }
            results.append(rec)

        if w_updated:
            self.w = torch.tensor(w_np, dtype=td, device=dev)

        return results

    def _forward_eval_chunk(
        self,
        member_indices: Sequence[int],
        examples: Sequence[TrialExample],
        c_vecs: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run M independent learn=False forward trials in one lockstep GPU pass.

        Each slot m in 0..M-1 uses member member_indices[m]'s fixed weights, routing gains,
        and channel permutation on examples[m], with fresh reset trial state and zero mutation
        of self's learned parameters.
        """
        M = len(examples)
        dev, td = self.device, self.dtype
        T = examples[0].spikes.shape[0]
        mid = T // 2
        dt = DT_MS
        E, Q = self.E, self.Q

        m_idx_t = torch.tensor(member_indices, dtype=torch.long, device=dev)
        if self.w_slow is not None:
            m_list_w = list(member_indices)
            w_min = float(self.plast_cfg.w_min) if self.plast_cfg is not None else 0.0
            w_max = float(self.plast_cfg.w_max) if self.plast_cfg is not None else 2.0
            wb_np = self.w_slow[m_list_w].copy()
            if self.w_fast is not None:
                wb_np = wb_np + self.w_fast[m_list_w]
            if self.w_ctx is not None and c_vecs is not None:
                eff_c = c_vecs
                if self.cfg.context_entropy_gate and self.num_contexts > 1:
                    cp = np.clip(c_vecs, 1e-12, 1.0)
                    ent = -np.sum(cp * np.log(cp), axis=1, keepdims=True)
                    conf = np.clip(1.0 - ent / math.log(float(self.num_contexts)), 0.0, 1.0)
                    eff_c = c_vecs * conf
                wb_np = wb_np + np.einsum("im,ime->ie", eff_c, self.w_ctx[m_list_w])
            wb_np = np.clip(wb_np, w_min, w_max)
            w_base = torch.tensor(wb_np, dtype=td, device=dev)
        else:
            w_base = self.w[m_idx_t]  # [M, E]
        if self.routing_logits is not None:
            if self.ctx_routing_logits is not None and c_vecs is not None:
                m_list = list(member_indices)
                z_raw = self.routing_logits[m_list] + np.einsum("im,imck->ick", c_vecs, self.ctx_routing_logits[m_list])
                z = z_raw / max(1e-6, self.cfg.routing_temp)
                z = z - np.max(z, axis=2, keepdims=True)
                e_z = np.exp(z)
                route_p = e_z / np.sum(e_z, axis=2, keepdims=True)
            else:
                route_p = self.routing_distribution()[list(member_indices)]  # [M, 4, K]
            gain_np = self.K * route_p[:, self._edge_pre_ch_np, self._edge_dend_idx_np]
            w_eff = w_base * torch.tensor(gain_np, dtype=td, device=dev)
        else:
            w_eff = w_base

        sp_perm_np = np.zeros((M, T, NUM_CHANNELS), dtype=np.float64)
        for m, (b, ex) in enumerate(zip(member_indices, examples)):
            for ch in range(NUM_CHANNELS):
                sp_perm_np[m, :, self.channel_perms[b, ch]] = (ex.spikes[:, ch] > 0.5).astype(np.float64)
        i_ext_seq = torch.tensor(sp_perm_np * self.input_current_pA, dtype=td, device=dev)

        # Fresh local trial state [M, ...]
        v_in = torch.full((M, NUM_CHANNELS), self.in_cfg.e_leak_mV, dtype=td, device=dev)
        ref_in = torch.zeros((M, NUM_CHANNELS), dtype=td, device=dev)
        v_out = torch.full((M, self.num_out, self.n_comp_out), self.out_cfg.e_leak_mV, dtype=td, device=dev)
        w_a_out = torch.zeros((M, self.num_out), dtype=td, device=dev)
        ref_out = torch.zeros((M, self.num_out), dtype=td, device=dev)
        soma_ap_g = torch.zeros((M, self.num_out), dtype=td, device=dev)
        dcaap_m_e = torch.zeros((M * self.num_out, self.K), dtype=td, device=dev)
        dcaap_h_e = torch.ones((M * self.num_out, self.K), dtype=td, device=dev)
        dcaap_r_e = torch.zeros((M * self.num_out, self.K), dtype=td, device=dev)
        dcaap_ref_e = torch.zeros((M * self.num_out, self.K), dtype=td, device=dev)

        u = torch.full((M, E), self.syn_cfg.u_baseline, dtype=td, device=dev)
        x = torch.ones((M, E), dtype=td, device=dev)
        last_stp_t_ms = torch.zeros((M, E), dtype=td, device=dev)
        s_decay = torch.zeros((M, E), dtype=td, device=dev)
        sw_decay = torch.zeros((M, E), dtype=td, device=dev)
        s_rise = torch.zeros((M, E), dtype=td, device=dev)
        sw_rise = torch.zeros((M, E), dtype=td, device=dev)
        if self._has_nmda:
            sw_nmda_decay = torch.zeros((M, E), dtype=td, device=dev)
            sw_nmda_rise = torch.zeros((M, E), dtype=td, device=dev)
        if self._is_minimal_na:
            v0_e = torch.full((M, self.num_out), self.out_cfg.e_leak_mV, dtype=td, device=dev)
            m_na_e, _, h_na_e, _ = _minimal_na_nav_kinetics(v0_e)
            n_k_e, _ = _minimal_na_kv_kinetics(v0_e)
            in_spike_e = torch.zeros((M, self.num_out), dtype=torch.bool, device=dev)
        q_valid = torch.zeros((M, E, Q), dtype=torch.bool, device=dev)
        q_t_arr = torch.zeros((M, E, Q), dtype=td, device=dev)
        q_rel_buf = torch.zeros((M, E, Q), dtype=td, device=dev)
        q_wcap = torch.zeros((M, E, Q), dtype=td, device=dev)

        exp_d_syn = math.exp(-dt / self.syn_cfg.tau_decay_ms)
        has_rise = self.syn_cfg.tau_rise_ms > 0.0
        exp_r_syn = math.exp(-dt / self.syn_cfg.tau_rise_ms) if has_rise else 1.0
        g_bar = self.syn_cfg.g_bar_nS
        biexp_norm = self._biexp_norm
        has_nmda = self._has_nmda
        has_nmda_rise = has_nmda and (self.syn_cfg.tau_rise_nmda_ms > 0.0)
        exp_dn_syn = math.exp(-dt / self.syn_cfg.tau_decay_nmda_ms) if has_nmda else 1.0
        exp_rn_syn = math.exp(-dt / self.syn_cfg.tau_rise_nmda_ms) if has_nmda_rise else 1.0
        biexp_norm_nmda = self._biexp_norm_nmda
        g_bar_nmda = self.syn_cfg.g_bar_nmda_nS
        is_minimal_na = self._is_minimal_na
        n_sub_mna = int(self.out_cfg.minimal_na_substeps)

        c_in_dt = self.in_cfg.c_soma_pF / dt
        diag_in = c_in_dt + self.in_cfg.g_leak_soma_nS
        gl_el_in = self.in_cfg.g_leak_soma_nS * self.in_cfg.e_leak_mV
        v_reset_in = self.in_cfg.v_reset_ais_mV
        v_thresh_in = self.in_cfg.v_thresh_ais_mV
        t_ref_in = self.in_cfg.t_ref_ms

        has_soma_ap = self.out_cfg.soma_ap_pulse_g_nS > 0.0
        exp_soma_ap = math.exp(-dt / self.out_cfg.soma_ap_pulse_tau_ms) if has_soma_ap else 1.0
        near_thresh_v = self.out_cfg.v_thresh_ais_mV - 6.0 * self.out_cfg.delta_t_ais_mV
        n_sub_adex = int(self.solver_cfg.adex_substeps)

        U_stp = self.syn_cfg.u_baseline
        fac_en = self.syn_cfg.facilitation_enabled
        tau_f = self.syn_cfg.tau_f_ms
        tau_d_stp = self.syn_cfg.tau_d_ms
        delay_ms = self.syn_cfg.delay_ms

        c_early = torch.zeros((M, self.num_out), dtype=td, device=dev)
        c_late = torch.zeros((M, self.num_out), dtype=td, device=dev)
        v_s_max = torch.full((M, self.num_out), -1e9, dtype=td, device=dev)
        v_d_max = torch.full((M, self.num_out, self.K), -1e9, dtype=td, device=dev)
        need_temp = self.cfg.temporal_feature_mode != "peak_only"
        split35 = int(round(35.0 / DT_MS))
        t_peak_d = torch.zeros((M, self.num_out, self.K), dtype=td, device=dev) if need_temp else None
        dur_m55_d = torch.zeros((M, self.num_out, self.K), dtype=td, device=dev) if need_temp else None
        integ_d = torch.zeros((M, self.num_out, self.K), dtype=td, device=dev) if need_temp else None
        vd_early_d = torch.full((M, self.num_out, self.K), -1e9, dtype=td, device=dev) if need_temp else None
        vd_late_d = torch.full((M, self.num_out, self.K), -1e9, dtype=td, device=dev) if need_temp else None
        need_q4 = self.cfg.temporal_feature_mode == "four_window_dend"
        q4_len = max(1, T // 4)
        vd_q4_d = torch.full((M, self.num_out, 4, self.K), -1e9, dtype=td, device=dev) if need_q4 else None

        t_cur = 0.0
        for t_idx in range(T):
            t_next = t_cur + dt

            s_decay = s_decay * exp_d_syn
            sw_decay = sw_decay * exp_d_syn
            if has_rise:
                s_rise = s_rise * exp_r_syn
                sw_rise = sw_rise * exp_r_syn
            if has_nmda:
                sw_nmda_decay = sw_nmda_decay * exp_dn_syn
                if has_nmda_rise:
                    sw_nmda_rise = sw_nmda_rise * exp_rn_syn

            due = q_valid & (q_t_arr <= t_next + 1e-12)
            rem = torch.clamp(t_next - q_t_arr, min=0.0)
            fd = torch.exp(-rem / self.syn_cfg.tau_decay_ms)
            s_decay = s_decay + torch.where(due, q_rel_buf * fd, 0.0).sum(dim=-1)
            sw_decay = sw_decay + torch.where(due, q_rel_buf * q_wcap * fd, 0.0).sum(dim=-1)
            if has_rise:
                fr = torch.exp(-rem / self.syn_cfg.tau_rise_ms)
                s_rise = s_rise + torch.where(due, q_rel_buf * fr, 0.0).sum(dim=-1)
                sw_rise = sw_rise + torch.where(due, q_rel_buf * q_wcap * fr, 0.0).sum(dim=-1)
            if has_nmda:
                fd_n = torch.exp(-rem / self.syn_cfg.tau_decay_nmda_ms)
                sw_nmda_decay = sw_nmda_decay + torch.where(due, q_rel_buf * q_wcap * fd_n, 0.0).sum(dim=-1)
                if has_nmda_rise:
                    fr_n = torch.exp(-rem / self.syn_cfg.tau_rise_nmda_ms)
                    sw_nmda_rise = sw_nmda_rise + torch.where(due, q_rel_buf * q_wcap * fr_n, 0.0).sum(dim=-1)
            q_valid = q_valid & (~due)

            sw_eff = biexp_norm * (sw_decay - sw_rise) if has_rise else sw_decay
            g_edge = g_bar * sw_eff
            g_ampa_out = torch.matmul(g_edge, self._edge_to_out_comp).view(M * self.num_out, self.n_comp_out)
            if has_nmda:
                sw_n_eff = biexp_norm_nmda * (sw_nmda_decay - sw_nmda_rise) if has_nmda_rise else sw_nmda_decay
                g_nmda_raw_out = torch.matmul(g_bar_nmda * sw_n_eff, self._edge_to_out_comp).view(M * self.num_out, self.n_comp_out)

            is_ref_in = ref_in > 0.0
            v_prev_in = v_in
            rhs_in = c_in_dt * v_in + gl_el_in + i_ext_seq[:, t_idx, :]
            v_next_in = torch.where(is_ref_in, torch.full_like(v_in, v_reset_in), rhs_in / diag_in)
            ref_in = torch.clamp(ref_in - dt, min=0.0)
            crossed_in = (~is_ref_in) & (v_next_in >= v_thresh_in)
            dv_in = torch.clamp(v_next_in - v_prev_in, min=1e-12)
            frac_in = torch.clamp((v_thresh_in - v_prev_in) / dv_in, 0.0, 1.0)
            t_emit_in = torch.where(crossed_in, t_cur + frac_in * dt, torch.full_like(v_in, float("nan")))
            v_in = torch.where(crossed_in, torch.full_like(v_next_in, v_reset_in), v_next_in)
            ref_in = torch.where(crossed_in, torch.full_like(ref_in, t_ref_in), ref_in)

            v_flat = v_out.view(M * self.num_out, self.n_comp_out)
            w_a_flat = w_a_out.view(M * self.num_out)
            ref_flat = ref_out.view(M * self.num_out)
            sap_flat = soma_ap_g.view(M * self.num_out)
            if has_soma_ap:
                sap_flat = sap_flat * exp_soma_ap
            if self.out_cfg.dendritic_mode != "linear":
                i_act = torch.zeros_like(v_flat)
                if dcaap_has_kinetics(self.out_cfg):
                    ia, dcaap_m_e, dcaap_h_e, dcaap_r_e, dcaap_ref_e = dcaap_kinetic_step(
                        v_flat[:, : self.K], dcaap_m_e, dcaap_h_e, dcaap_r_e, dcaap_ref_e, self.out_cfg, dt
                    )
                    i_act[:, : self.K] = ia
                else:
                    i_act[:, : self.K] = dendritic_active_current(v_flat[:, : self.K], self.out_cfg)
                rhs_const = self.g_L_E_L_out.unsqueeze(0) - i_act
            else:
                rhs_const = self.g_L_E_L_out.unsqueeze(0)
            if has_nmda:
                g_nmda_eff = g_nmda_raw_out * nmda_mg_block(v_flat, self.out_cfg.mg_mM)
                g_syn_tot_base = g_ampa_out + g_nmda_eff
                g_syn_e_base = g_ampa_out * self.out_cfg.e_ampa_mV + g_nmda_eff * self.out_cfg.e_nmda_mV
            else:
                g_syn_tot_base = g_ampa_out
                g_syn_e_base = g_ampa_out * self.out_cfg.e_ampa_mV

            if is_minimal_na:
                v_m, w_m, m_m, h_m, n_m, isp_m, spk_m, _ = self._minimal_na_substep_loop(
                    v_flat, w_a_flat,
                    m_na_e.view(M * self.num_out),
                    h_na_e.view(M * self.num_out),
                    n_k_e.view(M * self.num_out),
                    in_spike_e.view(M * self.num_out),
                    g_syn_tot_base, g_syn_e_base, rhs_const, dt, n_sub_mna, t_cur,
                )
                v_out = v_m.view(M, self.num_out, self.n_comp_out)
                w_a_out = w_m.view(M, self.num_out)
                m_na_e = m_m.view(M, self.num_out)
                h_na_e = h_m.view(M, self.num_out)
                n_k_e = n_m.view(M, self.num_out)
                in_spike_e = isp_m.view(M, self.num_out)
                spiked_out = spk_m.view(M, self.num_out)
            else:
                near_thresh = v_flat[:, self.ais_idx] > near_thresh_v
                v1, w1, r1, sap1, spk1, _ = self._adex_substep_loop(
                    v_flat, w_a_flat, ref_flat, sap_flat, g_syn_tot_base, g_syn_e_base, rhs_const,
                    dt, 1, t_cur, has_soma_ap,
                )
                v4, w4, r4, sap4, spk4, _ = self._adex_substep_loop(
                    v_flat, w_a_flat, ref_flat, sap_flat, g_syn_tot_base, g_syn_e_base, rhs_const,
                    dt, n_sub_adex, t_cur, has_soma_ap,
                )
                nt_2d = near_thresh.unsqueeze(-1)
                v_out = torch.where(nt_2d, v4, v1).view(M, self.num_out, self.n_comp_out)
                w_a_out = torch.where(near_thresh, w4, w1).view(M, self.num_out)
                ref_out = torch.where(near_thresh, r4, r1).view(M, self.num_out)
                soma_ap_g = torch.where(near_thresh, sap4, sap1).view(M, self.num_out)
                spiked_out = torch.where(near_thresh, spk4, spk1).view(M, self.num_out)

            spk_f = spiked_out.to(td)
            if t_idx < mid:
                c_early = c_early + spk_f
            else:
                c_late = c_late + spk_f
            v_s_max = torch.maximum(v_s_max, v_out[:, :, self.soma_idx])
            vd_cur = v_out[:, :, : self.K]
            if need_temp:
                better = vd_cur > v_d_max
                t_peak_d = torch.where(better, torch.full_like(t_peak_d, float(t_idx) * DT_MS), t_peak_d)
                dur_m55_d = dur_m55_d + (vd_cur > -55.0).to(td) * DT_MS
                integ_d = integ_d + torch.clamp(vd_cur + 71.0, min=0.0) * (DT_MS / 1000.0)
                if t_idx < split35:
                    vd_early_d = torch.maximum(vd_early_d, vd_cur)
                else:
                    vd_late_d = torch.maximum(vd_late_d, vd_cur)
                if need_q4:
                    qi = min(3, t_idx // q4_len)
                    vd_q4_d[:, :, qi, :] = torch.maximum(vd_q4_d[:, :, qi, :], vd_cur)
            v_d_max = torch.maximum(v_d_max, vd_cur)

            pre_spiked = crossed_in[:, self.edge_pre_ch]
            t_pre_emit = t_emit_in[:, self.edge_pre_ch]
            t_sp = torch.where(pre_spiked, t_pre_emit, last_stp_t_ms)
            dt_e = torch.clamp(t_sp - last_stp_t_ms, min=0.0)
            if fac_en:
                u_val = U_stp + (u - U_stp) * torch.exp(-dt_e / tau_f)
                u_plus = torch.clamp(u_val + U_stp * (1.0 - u_val), 0.0, 1.0)
            else:
                u_plus = torch.full_like(u, U_stp)
            x_val = 1.0 - (1.0 - x) * torch.exp(-dt_e / tau_d_stp)
            q_r = u_plus * x_val
            x_plus = torch.clamp(x_val - q_r, 0.0, 1.0)
            u = torch.where(pre_spiked, u_plus, u)
            x = torch.where(pre_spiked, x_plus, x)
            last_stp_t_ms = torch.where(pre_spiked, t_sp, last_stp_t_ms)

            slot = t_idx % Q
            q_valid[:, :, slot] = pre_spiked
            q_t_arr[:, :, slot] = t_sp + delay_ms
            q_rel_buf[:, :, slot] = q_r
            q_wcap[:, :, slot] = w_eff

            t_cur = t_next

        early_np = c_early.detach().cpu().numpy()
        late_np = c_late.detach().cpu().numpy()
        extra = None
        if need_temp:
            extra = (
                t_peak_d.detach().cpu().numpy(),
                dur_m55_d.detach().cpu().numpy(),
                integ_d.detach().cpu().numpy(),
                vd_early_d.detach().cpu().numpy(),
                vd_late_d.detach().cpu().numpy(),
                vd_q4_d.detach().cpu().numpy() if need_q4 else None,
            )
        return early_np, late_np, early_np + late_np, v_s_max.detach().cpu().numpy(), v_d_max.detach().cpu().numpy(), extra

    def evaluate_trials_batch(
        self,
        trials_per_member: Sequence[Sequence[TrialExample]],
        *,
        use_oracle_context: Union[bool, Sequence[bool]] = True,
        eval_chunk_size: int = 600,
    ) -> List[Dict[str, float]]:
        """Evaluate fixed-weight networks across N trials per member.

        Because learn=False trials reset neural state before every trial and never mutate weights,
        the T-step neural forward passes are independent across trials and are batched across
        (member, trial) pairs in chunks of eval_chunk_size, while context EMA and readout
        predictions are applied in exact sequential trial order per member.
        """
        if len(trials_per_member) != self.B:
            raise ValueError(f"Expected {self.B} trial lists, got {len(trials_per_member)}")
        n_trials = len(trials_per_member[0])
        for tl in trials_per_member:
            if len(tl) != n_trials:
                raise ValueError("All batch members must have equal trial count in evaluate_trials_batch")

        oracle_flags = (
            [bool(use_oracle_context)] * self.B
            if isinstance(use_oracle_context, bool)
            else [bool(x) for x in use_oracle_context]
        )

        t0 = time.perf_counter()
        # Flatten (b, ti) pairs in trial-major order and run neural forward passes in GPU chunks
        flat_members: List[int] = []
        flat_exs: List[TrialExample] = []
        for ti in range(n_trials):
            for b in range(self.B):
                flat_members.append(b)
                flat_exs.append(trials_per_member[b][ti])

        total_pairs = len(flat_exs)
        early_all = np.empty((total_pairs, self.num_out), dtype=np.float64)
        late_all = np.empty((total_pairs, self.num_out), dtype=np.float64)
        counts_all = np.empty((total_pairs, self.num_out), dtype=np.float64)
        vs_all = np.empty((total_pairs, self.num_out), dtype=np.float64)
        vd_all = np.empty((total_pairs, self.num_out, self.K), dtype=np.float64)
        need_temp = self.cfg.temporal_feature_mode != "peak_only"
        tp_all = np.empty((total_pairs, self.num_out, self.K), dtype=np.float64) if need_temp else None
        dur_all = np.empty((total_pairs, self.num_out, self.K), dtype=np.float64) if need_temp else None
        int_all = np.empty((total_pairs, self.num_out, self.K), dtype=np.float64) if need_temp else None
        vde_all = np.empty((total_pairs, self.num_out, self.K), dtype=np.float64) if need_temp else None
        vdl_all = np.empty((total_pairs, self.num_out, self.K), dtype=np.float64) if need_temp else None
        need_q4 = self.cfg.temporal_feature_mode == "four_window_dend"
        vdq4_all = np.empty((total_pairs, self.num_out, 4, self.K), dtype=np.float64) if need_q4 else None

        pre_eval_c_vecs: Optional[np.ndarray] = None
        pre_eval_c_preds: Optional[np.ndarray] = None
        if self.ctx_routing_logits is not None or self.w_ctx is not None:
            pre_eval_c_vecs = np.zeros((total_pairs, self.num_contexts), dtype=np.float64)
            pre_eval_c_preds = np.zeros((total_pairs,), dtype=np.int64)
            for ti in range(n_trials):
                for b in range(self.B):
                    idx = ti * self.B + b
                    ex = trials_per_member[b][ti]
                    oracle_ctx = ex.context_id if (oracle_flags[b] and ex.context_id >= 0) else None
                    cv, cp = self._infer_context_member(b, ex.spikes, oracle_context=oracle_ctx)
                    pre_eval_c_vecs[idx] = cv
                    pre_eval_c_preds[idx] = cp

        for start in range(0, total_pairs, eval_chunk_size):
            end = min(total_pairs, start + eval_chunk_size)
            e_c, l_c, cnt_c, vs_c, vd_c, extra = self._forward_eval_chunk(
                flat_members[start:end],
                flat_exs[start:end],
                c_vecs=pre_eval_c_vecs[start:end] if pre_eval_c_vecs is not None else None,
            )
            early_all[start:end] = e_c
            late_all[start:end] = l_c
            counts_all[start:end] = cnt_c
            vs_all[start:end] = vs_c
            vd_all[start:end] = vd_c
            if need_temp and extra is not None:
                tp_all[start:end] = extra[0]
                dur_all[start:end] = extra[1]
                int_all[start:end] = extra[2]
                vde_all[start:end] = extra[3]
                vdl_all[start:end] = extra[4]
                if need_q4 and extra[5] is not None:
                    vdq4_all[start:end] = extra[5]

        # Apply exact sequential context inference + readout prediction per member
        correct = np.zeros((self.B,), dtype=np.int64)
        ctx_correct = np.zeros((self.B,), dtype=np.int64)
        ctx_total = np.zeros((self.B,), dtype=np.int64)
        for ti in range(n_trials):
            for b in range(self.B):
                idx = ti * self.B + b
                ex = trials_per_member[b][ti]
                if pre_eval_c_vecs is not None and pre_eval_c_preds is not None:
                    c_vec, c_pred = pre_eval_c_vecs[idx], int(pre_eval_c_preds[idx])
                else:
                    oracle_ctx = ex.context_id if (oracle_flags[b] and ex.context_id >= 0) else None
                    c_vec, c_pred = self._infer_context_member(b, ex.spikes, oracle_context=oracle_ctx)

                if self.cfg.readout_mode == "H0_spike_count":
                    if counts_all[idx, 0] == counts_all[idx, 1]:
                        pred = 0 if vs_all[idx, 0] >= vs_all[idx, 1] else 1
                    else:
                        pred = int(np.argmax(counts_all[idx, :2]))
                elif self.cfg.readout_mode == "H1_branch_tiebreak":
                    if counts_all[idx, 0] == counts_all[idx, 1]:
                        comb0 = 0.5 * vs_all[idx, 0] + 0.5 * float(np.max(vd_all[idx, 0]))
                        comb1 = 0.5 * vs_all[idx, 1] + 0.5 * float(np.max(vd_all[idx, 1]))
                        pred = 0 if comb0 >= comb1 else 1
                    else:
                        pred = int(np.argmax(counts_all[idx, :2]))
                elif self.cfg.readout_mode in ("H3_shared_linear", "H3_branch_concat"):
                    raw_feat = self._build_readout_features_member(
                        counts_all[idx], early_all[idx], late_all[idx], vs_all[idx], vd_all[idx],
                        t_peak_dend=tp_all[idx] if need_temp else None,
                        dur_m55=dur_all[idx] if need_temp else None,
                        integ_dend=int_all[idx] if need_temp else None,
                        v_dend_early=vde_all[idx] if need_temp else None,
                        v_dend_late=vdl_all[idx] if need_temp else None,
                        v_dend_q4=vdq4_all[idx] if need_q4 else None,
                    )
                    feat = self._transform_readout_features_member(b, raw_feat, learn=False)
                    logits = self.ro_W[b] @ feat + self.ro_b[b]
                    pred = int(np.argmax(logits))
                elif self.cfg.readout_mode == "H3_branch_specific":
                    raw_feat = self._build_readout_features_member(
                        counts_all[idx], early_all[idx], late_all[idx], vs_all[idx], vd_all[idx],
                        t_peak_dend=tp_all[idx] if need_temp else None,
                        dur_m55=dur_all[idx] if need_temp else None,
                        integ_dend=int_all[idx] if need_temp else None,
                        v_dend_early=vde_all[idx] if need_temp else None,
                        v_dend_late=vdl_all[idx] if need_temp else None,
                        v_dend_q4=vdq4_all[idx] if need_q4 else None,
                    )
                    feat = self._transform_readout_features_member(b, raw_feat, learn=False)
                    logits = np.zeros((2,), dtype=np.float64)
                    for m in range(self.num_contexts):
                        logits += c_vec[m] * (self.ro_W[b, m] @ feat + self.ro_b[b, m])
                    pred = int(np.argmax(logits))
                else:
                    raise ValueError(f"Unknown readout mode: {self.cfg.readout_mode}")

                correct[b] += int(pred == ex.label)
                if ex.context_id >= 0:
                    ctx_total[b] += 1
                    if c_pred == ex.context_id:
                        ctx_correct[b] += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n = max(1, n_trials)
        ms_per_trial_amortized = elapsed_ms / (n * self.B)
        return [
            {
                "acc": float(correct[b] / n),
                "context_id_acc": float(ctx_correct[b] / ctx_total[b]) if ctx_total[b] > 0 else 0.0,
                "ms_per_trial": ms_per_trial_amortized,
            }
            for b in range(self.B)
        ]


def run_uan_transfer_batch(
    cfg: Phase5Config,
    items: Sequence[Tuple[TaskPairId, SeedBundle]],
    ladder: bool = False,
) -> List[Dict[str, Any]]:
    """Run M independent (pair_id, seeds) UAN transfer experiments in batched mode.

    Executes the exact 4 protocol conditions (A_to_B, B_from_scratch, A_to_B_reset,
    A_to_B_frozen_shared) and full context suite, batching across all M items and
    across the 4 conditions (effective batch size 3*M during Task A, 4*M during Task B).
    """
    M = len(items)
    if M == 0:
        return []

    datasets = [generate_pair_dataset(pair_id, seeds) for pair_id, seeds in items]
    model_seeds = [seeds.model_init_seed for _, seeds in items]
    t_start = time.perf_counter()

    # Build one batched network of size 4*M holding:
    #   [0..M-1]:     A_to_B
    #   [M..2M-1]:    B_from_scratch
    #   [2M..3M-1]:   A_to_B_reset
    #   [3M..4M-1]:   A_to_B_frozen_shared
    # Wait: B_from_scratch must NOT train on Task A! So we run Task A on a 3*M network
    # or pass learn=False for [M..2M-1] and then reset_learned_representations([M..2M-1])!
    # Passing learn=False + reset_learned_representations([M..2M-1]) keeps a single 4*M allocation
    # and guarantees [M..2M-1] starts Task B in its exact pristine initial state.
    net = BatchedPhase5TransferNetwork(cfg, model_init_seeds=model_seeds * 4)
    acc_info = net.accounting()
    route_before = net.routing_distribution()[:M].copy()

    n_train_a = len(datasets[0]["train_a"])
    n_train_b = len(datasets[0]["train_b"])

    # Phase 1: Train Task A on A_to_B (0..M-1), A_to_B_reset (2M..3M-1), A_to_B_frozen_shared (3M..4M-1)
    learn_a_mask = ([True] * M) + ([False] * M) + ([True] * M) + ([True] * M)
    for ti in range(n_train_a):
        ex_a = [datasets[i]["train_a"][ti] for i in range(M)]
        net.run_trial_batch(ex_a * 4, learn=learn_a_mask, use_oracle_context=True)

    # Reset B_from_scratch (exact pristine init) and A_to_B_reset (Q3 control)
    net.reset_learned_representations(list(range(M, 3 * M)))

    # Evaluate Task A before Task B (we only need A_to_B's acc_a_before, but evaluating on 4M
    # with use_oracle_context=True updates context_state to oracle context 0; note scalar
    # only calls evaluate_trials(test_a) on net_ab, NOT on net_sc/net_rs/net_fr!
    # Since evaluate_trials(test_b) immediately follows with oracle_context=1, oracle context_state
    # is overwritten on trial 0 of test_b. Still, to keep net_sc/net_rs/net_fr 100% untouched,
    # snapshot/restore their context_state around test_a eval!)
    saved_ctx = net.context_state[M:].copy()
    eval_a_before = net.evaluate_trials_batch([ds["test_a"] for ds in datasets] * 4, use_oracle_context=True)
    net.context_state[M:] = saved_ctx
    acc_a_before = [eval_a_before[i]["acc"] for i in range(M)]
    c_a_batch = np.zeros((net.B, cfg.num_contexts), dtype=np.float64)
    c_a_batch[:, 0] = 1.0
    c_b_batch = np.zeros((net.B, cfg.num_contexts), dtype=np.float64)
    c_b_batch[:, min(1, cfg.num_contexts - 1)] = 1.0
    route_after_a = net.routing_distribution()[:M].copy()
    route_a_before = net.routing_distribution(c_a_batch)[:M].copy()
    net.consolidate_routing(list(range(M)) + list(range(3 * M, 4 * M)))
    net.consolidate_weights(list(range(M)) + list(range(3 * M, 4 * M)))
    w_after_a = net.w_slow[:M].copy() if net.w_slow is not None else net.w[:M].detach().cpu().numpy().copy()

    ckpts = LADDER_CHECKPOINTS if ladder else CHECKPOINTS
    ladder_endpoints = {6, 12, 30, 60} if ladder else set()

    # Phase 2: Task B learning curves for ALL 4 conditions simultaneously (batch size 4*M)
    test_b_all = [ds["test_b"] for ds in datasets] * 4
    test_a_all = [ds["test_a"] for ds in datasets] * 4
    ev0 = net.evaluate_trials_batch(test_b_all, use_oracle_context=True)
    curves_ab: List[Dict[int, float]] = [{0: ev0[i]["acc"]} for i in range(M)]
    curves_sc: List[Dict[int, float]] = [{0: ev0[M + i]["acc"]} for i in range(M)]
    curves_rs: List[Dict[int, float]] = [{0: ev0[2 * M + i]["acc"]} for i in range(M)]
    curves_fr: List[Dict[int, float]] = [{0: ev0[3 * M + i]["acc"]} for i in range(M)]
    ladder_a_after: List[Dict[int, float]] = [{} for _ in range(M)]
    ladder_route_snap: List[Dict[int, np.ndarray]] = [{} for _ in range(M)]

    freeze_b_mask = ([False] * (3 * M)) + ([True] * M)
    for idx in range(1, n_train_b + 1):
        ex_b = [datasets[i]["train_b"][idx - 1] for i in range(M)]
        net.run_trial_batch(ex_b * 4, learn=True, freeze_shared=freeze_b_mask, use_oracle_context=True)
        if idx in ckpts:
            saved_c = net.context_state.copy()
            ev_c = net.evaluate_trials_batch(test_b_all, use_oracle_context=True)
            for i in range(M):
                curves_ab[i][idx] = ev_c[i]["acc"]
                curves_sc[i][idx] = ev_c[M + i]["acc"]
                curves_rs[i][idx] = ev_c[2 * M + i]["acc"]
                curves_fr[i][idx] = ev_c[3 * M + i]["acc"]
            if idx in ladder_endpoints:
                net.context_state = saved_c.copy()
                ev_a_ep = net.evaluate_trials_batch(test_a_all, use_oracle_context=True)
                r_snap = net.routing_distribution()[:M].copy()
                for i in range(M):
                    ladder_a_after[i][idx] = ev_a_ep[i]["acc"]
                    ladder_route_snap[i][idx] = r_snap[i]
            if ladder:
                net.context_state = saved_c

    # Phase 3: Final context suite on A_to_B (run on a clean M-sized view by copying A_to_B state,
    # or running on net — running on net with [0..M-1] is exact and super fast!)
    eval_a_after_oracle = net.evaluate_trials_batch([ds["test_a"] for ds in datasets] * 4, use_oracle_context=True)
    eval_b_final_oracle = net.evaluate_trials_batch(test_b_all, use_oracle_context=True)
    eval_a_inferred = net.evaluate_trials_batch([ds["test_a"] for ds in datasets] * 4, use_oracle_context=False)
    eval_b_inferred = net.evaluate_trials_batch(test_b_all, use_oracle_context=False)
    eval_unknown = net.evaluate_trials_batch([ds["unknown_trials"] for ds in datasets] * 4, use_oracle_context=False)
    eval_transition = net.evaluate_trials_batch([ds["transition_trials"] for ds in datasets] * 4, use_oracle_context=False)

    route_after_b = net.routing_distribution()[:M].copy()
    route_ent_all = net.route_entropy()[:M]

    total_wall_s = time.perf_counter() - t_start
    wall_per_item_s = total_wall_s / M

    out_records: List[Dict[str, Any]] = []
    for i, (pair_id, seeds) in enumerate(items):
        curve_ab = curves_ab[i]
        curve_sc = curves_sc[i]
        curve_rs = curves_rs[i]
        curve_fr = curves_fr[i]
        aulc_ab = compute_aulc(curve_ab)
        aulc_sc = compute_aulc(curve_sc)
        aulc_rs = compute_aulc(curve_rs)
        aulc_fr = compute_aulc(curve_fr)
        acc_b_ab = curve_ab[60]
        acc_b_sc = curve_sc[60]
        acc_a_after = eval_a_after_oracle[i]["acc"]
        delta_b = acc_b_ab - acc_b_sc
        delta_aulc = aulc_ab - aulc_sc
        route_shift_ab = float(np.mean(np.abs(route_after_b[i] - route_after_a[i])))
        init_l1_shift = float(np.mean(np.abs(route_after_a[i] - route_before[i])))

        out_records.append(
            {
                "model_family": "UAN_online_float64",
                "config": cfg.to_dict(),
                "pair_id": pair_id,
                "seeds": seeds.to_dict(),
                "accounting": acc_info.to_dict(),
                "acc_a_before": acc_a_before[i],
                "acc_a_after": acc_a_after,
                "forgetting": acc_a_before[i] - acc_a_after,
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
                    "acc_a_oracle": eval_a_after_oracle[i]["acc"],
                    "acc_b_oracle": eval_b_final_oracle[i]["acc"],
                    "acc_a_inferred": eval_a_inferred[i]["acc"],
                    "acc_b_inferred": eval_b_inferred[i]["acc"],
                    "context_id_acc_a": eval_a_inferred[i]["context_id_acc"],
                    "context_id_acc_b": eval_b_inferred[i]["context_id_acc"],
                    "acc_unknown": eval_unknown[i]["acc"],
                    "acc_transition": eval_transition[i]["acc"],
                    "context_id_acc_transition": eval_transition[i]["context_id_acc"],
                },
                "routing_metrics": (
                    compute_routing_telemetry(
                        route_before[i],
                        route_after_a[i],
                        route_after_b[i],
                        route_a_before=route_a_before[i],
                        route_a_after=net.routing_distribution(c_a_batch)[i].copy(),
                        route_b_after=net.routing_distribution(c_b_batch)[i].copy(),
                        omega=net.routing_omega[i] if net.routing_omega is not None else None,
                    )
                    if (ladder or cfg.weight_consolidation_mode != "none")
                    else compute_routing_telemetry(route_before[i], route_after_a[i], route_after_b[i])
                ),
                **({
                    "weight_metrics": compute_weight_telemetry(
                        w_after_a[i],
                        net.w_slow[i].copy() if net.w_slow is not None else net.w[i].detach().cpu().numpy().copy(),
                        w_omega=net.w_omega[i] if net.w_omega is not None else None,
                        w_fast=net.w_fast[i] if net.w_fast is not None else None,
                        w_ctx=net.w_ctx[i] if net.w_ctx is not None else None,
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
                            "acc_a_after": ladder_a_after[i][t_pts[-1]],
                            "forgetting": acc_a_before[i] - ladder_a_after[i][t_pts[-1]],
                            "joint": 0.5 * (ladder_a_after[i][t_pts[-1]] + curve_ab[t_pts[-1]]),
                            "negative_transfer": bool(
                                (curve_ab[t_pts[-1]] - curve_sc[t_pts[-1]]) < -0.02
                                or (compute_aulc(curve_ab, t_pts) - compute_aulc(curve_sc, t_pts)) < -0.02
                            ),
                            "routing_telemetry": compute_routing_telemetry(route_before[i], route_after_a[i], ladder_route_snap[i][t_pts[-1]]),
                        }
                        for tier, t_pts in LADDER_BUDGETS.items()
                    }
                } if ladder else {}),
                "runtime": {
                    "training_procedure": "one_pass_online_float64_batched",
                    "precision_mode": cfg.precision_mode,
                    "device": str(net.device),
                    "batch_items": M,
                    "effective_gpu_batch": 4 * M,
                    "batch_total_wall_s": total_wall_s,
                    "total_wall_s": wall_per_item_s,
                    "inference_ms_per_trial": eval_b_final_oracle[i]["ms_per_trial"],
                },
            }
        )

    return out_records
