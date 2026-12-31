"""Phase 5C.9 WP1 & WP4: 9-Stage Temporal Information Trace & Dendrite->Soma->AIS Bottleneck.

Analysis and attribution only (neuron, synapse, routing, and readout mechanisms unchanged).
Runs all 6 corrected-baseline learned-routing conditions (P2, P3, P3-H x {adex, minimal_na},
NMDA off, canonical P2 protocol) on fresh dev seeds [2871..2880] (primary) and [2881..2890]
(independent replication), strictly avoiding all prior dev seeds and locked confirmation
seeds [901..910].

Outputs:
  - docs/validation/V0_8_0_PHASE5C9_WP1_INFORMATION_TRACE.json
  - docs/validation/V0_8_0_PHASE5C9_WP4_AIS_LOSS.json
  - Scratch cache (outside repo, in ../_5c9/cache/) for WP2 and WP3 downstream attribution
    without redundant re-simulation.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_ampa_normalization_revalidation import build_configs
from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    DURATION_MS,
    NUM_STEPS,
    Phase5Config,
    SeedBundle,
    TrialExample,
    _poisson_burst,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS_PRIMARY = [2871, 2872, 2873, 2874, 2875, 2876, 2877, 2878, 2879, 2880]
SEEDS_REPLICATION = [2881, 2882, 2883, 2884, 2885, 2886, 2887, 2888, 2889, 2890]

CONDITION_ORDER = [
    "P2_adex_nmdaOff_learned",
    "P2_minimal_na_nmdaOff_learned",
    "P3_adex_nmdaOff_learned",
    "P3_minimal_na_nmdaOff_learned",
    "P3H_adex_nmdaOff_learned",
    "P3H_minimal_na_nmdaOff_learned",
]

STAGE_NAMES = [
    "stage1_input_events",
    "stage2_synapse_conductance",
    "stage3_dendritic_voltage",
    "stage4_somatic_voltage",
    "stage5_ais_voltage",
    "stage6_output_spike_count",
    "stage7_output_spike_timing",
    "stage8a_readout_features",
    "stage8b_readout_logits",
]

SCRATCH_DIR = Path(__file__).resolve().parents[2] / "_5c9"
CACHE_DIR = SCRATCH_DIR / "cache"
LOG_PATH = SCRATCH_DIR / "wp1_4.log"
OUT_WP1 = Path("docs/validation/V0_8_0_PHASE5C9_WP1_INFORMATION_TRACE.json")
OUT_WP4 = Path("docs/validation/V0_8_0_PHASE5C9_WP4_AIS_LOSS.json")

# Two-sided t critical values for 95% CI (df = n - 1)
TCRIT = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    19: 2.0930,
}


def ci95(vals: List[float]) -> List[float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    tc = TCRIT.get(n - 1, 1.96)
    return [round(m - tc * se, 4), round(m + tc * se, 4)]


def free_ram_gb() -> float:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / (1024.0 ** 3)
    return 99.0


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def wait_for_ram(min_gb: float = 1.5) -> None:
    while True:
        avail = free_ram_gb()
        if avail >= min_gb:
            return
        log(f"RAM low ({avail:.2f} GB < {min_gb:.2f} GB); waiting 45s...")
        time.sleep(45)


def fit_eval_decoders(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    lam: float = 1.0,
) -> Dict[str, Any]:
    """Fit standardized linear Ridge and RBF-kernel Ridge strictly on (X_tr, y_tr).

    Zero test leakage: mean, std, linear weights, and kernel duals are computed
    exclusively from X_tr and y_tr.
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)

    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    t_tr = np.where(y_tr == 1, 1.0, -1.0)

    # Linear L2-regularized Ridge classifier (unpenalized bias)
    A_tr = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    A_te = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    reg = np.eye(A_tr.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 1e-6
    w_lin = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ t_tr)
    scores_tr = A_tr @ w_lin
    scores_te = A_te @ w_lin
    acc_lin_tr = float(np.mean((scores_tr >= 0.0).astype(int) == y_tr))
    acc_lin_te = float(np.mean((scores_te >= 0.0).astype(int) == y_te))

    # Nonlinear RBF-kernel Ridge (gamma = 1 / max(1, d))
    d = max(1, Z_tr.shape[1])
    gamma = 1.0 / float(d)
    sq_tr = np.sum(Z_tr ** 2, axis=1, keepdims=True)
    D_tr = np.maximum(0.0, sq_tr + sq_tr.T - 2.0 * (Z_tr @ Z_tr.T))
    K_tr = np.exp(-gamma * D_tr)
    alpha = np.linalg.solve(K_tr + lam * np.eye(K_tr.shape[0], dtype=np.float64), t_tr)

    sq_te = np.sum(Z_te ** 2, axis=1, keepdims=True)
    D_te = np.maximum(0.0, sq_te + sq_tr.T - 2.0 * (Z_te @ Z_tr.T))
    K_te = np.exp(-gamma * D_te)
    acc_rbf_te = float(np.mean(((K_te @ alpha) >= 0.0).astype(int) == y_te))

    return {
        "linear_test_acc": acc_lin_te,
        "linear_train_acc": acc_lin_tr,
        "rbf_test_acc": acc_rbf_te,
        "w_lin": w_lin[:-1],
        "b_lin": float(w_lin[-1]),
        "mu": mu.reshape(-1),
        "sd": sd.reshape(-1),
    }


def extract_stage_features(ex: TrialExample, out: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Extract deterministic per-trial feature vectors for all 8 internal/readout stages."""
    spk_in = np.asarray(ex.spikes, dtype=np.float64)  # [T, 4]
    T = spk_in.shape[0]
    mid = T // 2
    t_grid = np.arange(T, dtype=np.float64) * DT_MS  # ms

    # Stage 1: Input event streams
    s1: List[float] = []
    for ch in range(spk_in.shape[1]):
        c = spk_in[:, ch]
        tot = float(np.sum(c))
        early = float(np.sum(c[:mid]))
        late = float(np.sum(c[mid:]))
        com = float(np.sum(c * t_grid) / tot) if tot > 0 else float(T * DT_MS)
        s1.extend([tot, early, late, com])

    tr = out["traces"]
    dg = out["diagnostics"]
    v_out = tr["v_out"]  # [T, num_out, K+2]
    spk_out = tr["spk_out"].astype(np.float64)  # [T, num_out]
    spkt_out = tr["spkt_out"]  # [T, num_out]
    u_tr = tr["u"]
    x_tr = tr["x"]
    g_ampa = dg["g_ampa_dend"]  # [T, num_out, K]
    g_nmda = dg["g_nmda_dend"]  # [T, num_out, K]
    num_out = v_out.shape[1]
    K = g_ampa.shape[2]

    # Stage 2: Presynaptic release (u, x) and receptor conductance (g_ampa, g_nmda)
    s2: List[float] = []
    for g_arr in (g_ampa, g_nmda):
        for ui in range(num_out):
            for k in range(K):
                seq = g_arr[:, ui, k]
                s2.extend([
                    float(np.mean(seq[:mid])),
                    float(np.mean(seq[mid:])),
                    float(np.max(seq)),
                    float(np.sum(seq)),
                ])
    s2.extend([
        float(np.mean(u_tr[:mid])), float(np.mean(u_tr[mid:])), float(np.std(u_tr[mid:])),
        float(np.mean(x_tr[:mid])), float(np.mean(x_tr[mid:])), float(np.std(x_tr[mid:])),
    ])

    def _v_feats(seq: np.ndarray) -> List[float]:
        rel = np.maximum(0.0, seq + 71.0)
        return [
            float(np.mean(seq[:mid])),
            float(np.mean(seq[mid:])),
            float(np.max(seq)),
            float(np.argmax(seq) * DT_MS),
            float(np.sum(rel)),
        ]

    # Stage 3: Dendritic voltages
    s3: List[float] = []
    for ui in range(num_out):
        for k in range(K):
            s3.extend(_v_feats(v_out[:, ui, k]))

    # Stage 4: Somatic voltage
    s4: List[float] = []
    for ui in range(num_out):
        s4.extend(_v_feats(v_out[:, ui, K]))

    # Stage 5: AIS voltage
    s5: List[float] = []
    for ui in range(num_out):
        s5.extend(_v_feats(v_out[:, ui, K + 1]))

    # Stage 6: Output spike count
    counts = np.sum(spk_out, axis=0)
    s6 = counts.tolist()

    # Stage 7: Output spike-time sequence + pure timing features
    s7: List[float] = []
    s7_timing_only: List[float] = []
    first_ts: List[float] = []
    for ui in range(num_out):
        c_tot = float(counts[ui])
        c_early = float(np.sum(spk_out[:mid, ui]))
        c_late = float(np.sum(spk_out[mid:, ui]))
        valid = spkt_out[:, ui][np.isfinite(spkt_out[:, ui])]
        t_first = float(np.min(valid)) if len(valid) > 0 else float(T * DT_MS)
        t_last = float(np.max(valid)) if len(valid) > 0 else float(T * DT_MS)
        t_mean = float(np.mean(valid)) if len(valid) > 0 else float(T * DT_MS)
        frac_early = (c_early / c_tot) if c_tot > 0.0 else 0.5
        first_ts.append(t_first)
        s7.extend([c_tot, c_early, c_late, t_first, t_last, t_mean])
        s7_timing_only.extend([t_first, t_last, t_mean, frac_early])
    s7.append(first_ts[0] - first_ts[1])
    s7_timing_only.append(first_ts[0] - first_ts[1])

    # Stage 8a & 8b: Readout features & logits
    s8a = np.asarray(dg["readout_feat"], dtype=np.float64)
    s8b = np.asarray(dg["readout_logits"], dtype=np.float64)

    return {
        "stage1_input_events": np.asarray(s1, dtype=np.float64),
        "stage2_synapse_conductance": np.asarray(s2, dtype=np.float64),
        "stage3_dendritic_voltage": np.asarray(s3, dtype=np.float64),
        "stage4_somatic_voltage": np.asarray(s4, dtype=np.float64),
        "stage5_ais_voltage": np.asarray(s5, dtype=np.float64),
        "stage6_output_spike_count": np.asarray(s6, dtype=np.float64),
        "stage7_output_spike_timing": np.asarray(s7, dtype=np.float64),
        "stage7_timing_only": np.asarray(s7_timing_only, dtype=np.float64),
        "stage8a_readout_features": s8a,
        "stage8b_readout_logits": s8b,
    }


def generate_shift_probes(pair_id: str, sb: SeedBundle, n_examples: int = 20) -> Dict[str, List[TrialExample]]:
    """Generate deterministic unseen-combination and context-shift evaluation probes.

    Strictly held-out evaluation sets; never seen during training.
    """
    rng = np.random.default_rng(sb.data_gen_seed * 31 + 77)
    half = n_examples // 2
    labels = [0] * half + [1] * (n_examples - half)
    order = rng.permutation(len(labels))

    probes: Dict[str, List[TrialExample]] = {}

    if pair_id == "P2_Cap7_PartialConflict_Reuse":
        # 1) Timing/rate context shift on Task B (delayed window + higher background + jitter)
        shifted_b: List[TrialExample] = []
        for idx in order:
            y = int(labels[idx])
            pair = (0, 2) if y == 0 else (1, 3)
            sp = _poisson_burst(rng, NUM_STEPS, DT_MS, pair, 25.0, 55.0, 100.0, 12.0, 2.0)
            shifted_b.append(TrialExample(spikes=sp, label=y, context_id=1, task_name="p2_shift_b"))
        probes["shift_timing_noise_b"] = shifted_b

        # 2) Unseen channel combinations: (0,3) vs (1,2) -- never appeared in partial_t1 {(0,1),(2,3)}
        #    or partial_t2 {(0,2),(1,3)}. Labeled by channel-0 presence (consistent with BOTH Task A & B:
        #    ch0 belongs to y=0 in both t1 and t2, ch3 belongs to y=1 in both; so (0,3) is a pure conflict
        #    probe while we also test single-channel reuse (0,) vs (3,)).
        unseen_single: List[TrialExample] = []
        for idx in order:
            y = int(labels[idx])
            ch = (0,) if y == 0 else (3,)  # consistent across Task A and Task B, but unseen single-ch
            sp = _poisson_burst(rng, NUM_STEPS, DT_MS, ch, 10.0, 40.0, 140.0, 5.0, 0.0)
            unseen_single.append(TrialExample(spikes=sp, label=y, context_id=1, task_name="p2_unseen_single_consistent"))
        probes["unseen_consistent_single"] = unseen_single

        # 3) Pure novel conflicting combinations (0,3) vs (1,2) -- record prediction balance & margin
        unseen_combo: List[TrialExample] = []
        for idx in order:
            y = int(labels[idx])
            pair = (0, 3) if y == 0 else (1, 2)
            sp = _poisson_burst(rng, NUM_STEPS, DT_MS, pair, 10.0, 40.0, 120.0, 5.0, 0.0)
            unseen_combo.append(TrialExample(spikes=sp, label=y, context_id=1, task_name="p2_unseen_combo_03_12"))
        probes["unseen_combo_03_12"] = unseen_combo
    else:
        # P3 and P3-H temporal sequence tasks:
        # 1) Temporal shift: onset delayed by +10 ms, higher background & jitter
        shifted_t: List[TrialExample] = []
        for idx in order:
            y = int(labels[idx])
            first, second = ((0, 2), (1, 3)) if y == 0 else ((1, 3), (0, 2))
            t1 = float(rng.uniform(22.0, 32.0))
            t2 = min(DURATION_MS - 16.0, t1 + 24.0)
            sp1 = _poisson_burst(rng, NUM_STEPS, DT_MS, first, t1, t1 + 14.0, 115.0, 12.0, 2.0)
            sp2 = _poisson_burst(rng, NUM_STEPS, DT_MS, second, t2, t2 + 14.0, 115.0, 0.0, 2.0)
            sp = np.clip(sp1 + sp2, 0.0, 1.0)
            shifted_t.append(TrialExample(spikes=sp, label=y, context_id=1, task_name="p3_shift_delayed_noisy"))
        probes["shift_timing_noise_b"] = shifted_t

        # 2) Unseen channel-pair combination for temporal order: (0,3) -> (1,2) vs (1,2) -> (0,3)
        #    Task B trained on (0,2)<->(1,3); here channel 0 still precedes channel 1 for y=0 (matching
        #    Task A's (0)->(1) rule!), while auxiliary channels (2,3) are swapped -- an unseen combination.
        unseen_order: List[TrialExample] = []
        for idx in order:
            y = int(labels[idx])
            first, second = ((0, 3), (1, 2)) if y == 0 else ((1, 2), (0, 3))
            t1 = float(rng.uniform(12.0, 24.0))
            t2 = min(DURATION_MS - 16.0, t1 + 24.0)
            sp1 = _poisson_burst(rng, NUM_STEPS, DT_MS, first, t1, t1 + 15.0, 120.0, 8.0, 1.0)
            sp2 = _poisson_burst(rng, NUM_STEPS, DT_MS, second, t2, t2 + 15.0, 120.0, 0.0, 1.0)
            sp = np.clip(sp1 + sp2, 0.0, 1.0)
            unseen_order.append(TrialExample(spikes=sp, label=y, context_id=1, task_name="p3_unseen_aux_swap"))
        probes["unseen_aux_swap_order"] = unseen_order

        # 3) Compressed gap (harder temporal discrimination)
        comp_gap: List[TrialExample] = []
        for idx in order:
            y = int(labels[idx])
            first, second = ((0, 2), (1, 3)) if y == 0 else ((1, 3), (0, 2))
            t1 = float(rng.uniform(14.0, 26.0))
            t2 = min(DURATION_MS - 14.0, t1 + 16.0)
            sp1 = _poisson_burst(rng, NUM_STEPS, DT_MS, first, t1, t1 + 12.0, 120.0, 10.0, 1.5)
            sp2 = _poisson_burst(rng, NUM_STEPS, DT_MS, second, t2, t2 + 12.0, 120.0, 0.0, 1.5)
            sp = np.clip(sp1 + sp2, 0.0, 1.0)
            comp_gap.append(TrialExample(spikes=sp, label=y, context_id=1, task_name="p3_compressed_gap"))
        probes["shift_compressed_gap"] = comp_gap

    return probes


def _eval_split(
    net: BatchedPhase5TransferNetwork,
    split_per_seed: List[List[TrialExample]],
    *,
    use_oracle_context: bool = False,
    full_stages: bool = True,
    need_readout_feat: bool = True,
) -> Dict[str, Any]:
    """Run learn=False evaluation on a split across all seeds in batch."""
    n_seeds = len(split_per_seed)
    n_trials = len(split_per_seed[0])
    all_keys = (STAGE_NAMES + ["stage7_timing_only"]) if full_stages else (["stage8a_readout_features"] if need_readout_feat else [])
    feats: List[Dict[str, List[np.ndarray]]] = [{k: [] for k in all_keys} for _ in range(n_seeds)]
    labels: List[List[int]] = [[int(split_per_seed[bi][i].label) for i in range(n_trials)] for bi in range(n_seeds)]
    preds: List[List[int]] = [[] for _ in range(n_seeds)]
    ctx_preds: List[List[int]] = [[] for _ in range(n_seeds)]
    ctx_true: List[List[int]] = [[int(split_per_seed[bi][i].context_id) for i in range(n_trials)] for bi in range(n_seeds)]

    for i in range(n_trials):
        exs = [split_per_seed[bi][i] for bi in range(n_seeds)]
        outs = net.run_trial_batch(
            exs,
            learn=False,
            use_oracle_context=use_oracle_context,
            record_traces=full_stages,
            record_full_diagnostics=(full_stages or need_readout_feat),
        )
        for bi in range(n_seeds):
            if full_stages:
                sf = extract_stage_features(exs[bi], outs[bi])
                for k in all_keys:
                    feats[bi][k].append(sf[k])
            elif need_readout_feat:
                feats[bi]["stage8a_readout_features"].append(np.asarray(outs[bi]["diagnostics"]["readout_feat"], dtype=np.float64))
            preds[bi].append(int(outs[bi]["pred"]))
            ctx_preds[bi].append(int(outs[bi]["context_pred"]))

    stacked: Dict[str, np.ndarray] = {}
    for k in all_keys:
        stacked[k] = np.stack([np.vstack(feats[bi][k]) for bi in range(n_seeds)], axis=0)  # [S, N, D]

    return {
        "features": stacked,
        "labels": np.asarray(labels, dtype=np.int64),
        "preds": np.asarray(preds, dtype=np.int64),
        "ctx_preds": np.asarray(ctx_preds, dtype=np.int64),
        "ctx_true": np.asarray(ctx_true, dtype=np.int64),
    }


def run_condition_trace(
    cname: str,
    pair_id: str,
    cfg: Phase5Config,
    seeds: List[int],
    cohort_tag: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train one condition across seeds and extract WP1, WP4, and cached WP2/WP3 arrays."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(pair_id, sb) for sb in bundles]
    inits = [sb.model_init_seed for sb in bundles]
    probes = [generate_shift_probes(pair_id, sb) for sb in bundles]

    net = BatchedPhase5TransferNetwork(cfg, inits)

    # Phase 1: Train Task A (60 trials)
    n_train_a = len(ds[0]["train_a"])
    for i in range(n_train_a):
        net.run_trial_batch([d["train_a"][i] for d in ds], learn=True)

    # Pre-Task-B evaluation on Task A (train_a and test_a) for retention/forgetting attribution
    eval_a_tr_pre = _eval_split(net, [d["train_a"] for d in ds], use_oracle_context=False, full_stages=False, need_readout_feat=True)
    eval_a_te_pre = _eval_split(net, [d["test_a"] for d in ds], use_oracle_context=False, full_stages=False, need_readout_feat=True)
    ro_W_pre = net.ro_W.copy()
    ro_b_pre = net.ro_b.copy()

    # Consolidate routing & weights, then train Task B (60 trials)
    net.consolidate_routing()
    net.consolidate_weights()
    for step in range(60):
        net.run_trial_batch([d["train_b"][step] for d in ds], learn=True)

    ro_W_post = net.ro_W.copy()
    ro_b_post = net.ro_b.copy()
    feat_ema_mean = net.feat_ema_mean.copy()
    feat_ema_var = net.feat_ema_var.copy()

    # Post-Task-B evaluations (all learn=False)
    eval_b_tr = _eval_split(net, [d["train_b"] for d in ds], use_oracle_context=False)
    eval_b_te = _eval_split(net, [d["test_b"] for d in ds], use_oracle_context=False)
    eval_b_te_oracle = _eval_split(net, [d["test_b"] for d in ds], use_oracle_context=True, full_stages=False, need_readout_feat=False)
    eval_a_tr_post = _eval_split(net, [d["train_a"] for d in ds], use_oracle_context=False, full_stages=False, need_readout_feat=True)
    eval_a_te_post = _eval_split(net, [d["test_a"] for d in ds], use_oracle_context=False, full_stages=False, need_readout_feat=True)

    # Shift & unseen-combination probes (inferred context)
    probe_names = list(probes[0].keys())
    eval_probes: Dict[str, Dict[str, Any]] = {}
    for pname in probe_names:
        eval_probes[pname] = _eval_split(net, [p[pname] for p in probes], use_oracle_context=False, full_stages=False, need_readout_feat=True)
    # Also evaluate dataset's built-in unknown_trials
    eval_unknown = _eval_split(net, [d["unknown_trials"] for d in ds], use_oracle_context=False, full_stages=False, need_readout_feat=True)

    # Save compact cache for WP2 & WP3 (outside repo in ../_5c9/cache/)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{cohort_tag}_{cname}.npz"
    npz_payload: Dict[str, Any] = {
        "seeds": np.asarray(seeds, dtype=np.int64),
        "ro_W_pre": ro_W_pre,
        "ro_b_pre": ro_b_pre,
        "ro_W_post": ro_W_post,
        "ro_b_post": ro_b_post,
        "feat_ema_mean": feat_ema_mean,
        "feat_ema_var": feat_ema_var,
        "b_tr_y": eval_b_tr["labels"],
        "b_tr_pred": eval_b_tr["preds"],
        "b_tr_ctx": eval_b_tr["ctx_preds"],
        "b_te_y": eval_b_te["labels"],
        "b_te_pred": eval_b_te["preds"],
        "b_te_ctx": eval_b_te["ctx_preds"],
        "b_te_oracle_pred": eval_b_te_oracle["preds"],
        "a_tr_pre_y": eval_a_tr_pre["labels"],
        "a_tr_pre_pred": eval_a_tr_pre["preds"],
        "a_te_pre_y": eval_a_te_pre["labels"],
        "a_te_pre_pred": eval_a_te_pre["preds"],
        "a_tr_post_y": eval_a_tr_post["labels"],
        "a_tr_post_pred": eval_a_tr_post["preds"],
        "a_te_post_y": eval_a_te_post["labels"],
        "a_te_post_pred": eval_a_te_post["preds"],
        "a_te_post_ctx": eval_a_te_post["ctx_preds"],
        "unk_y": eval_unknown["labels"],
        "unk_pred": eval_unknown["preds"],
        "unk_ctx": eval_unknown["ctx_preds"],
        "unk_feat": eval_unknown["features"]["stage8a_readout_features"],
    }
    for k in STAGE_NAMES + ["stage7_timing_only"]:
        npz_payload[f"b_tr_{k}"] = eval_b_tr["features"][k]
        npz_payload[f"b_te_{k}"] = eval_b_te["features"][k]
    npz_payload["a_tr_pre_s8a"] = eval_a_tr_pre["features"]["stage8a_readout_features"]
    npz_payload["a_te_pre_s8a"] = eval_a_te_pre["features"]["stage8a_readout_features"]
    npz_payload["a_tr_post_s8a"] = eval_a_tr_post["features"]["stage8a_readout_features"]
    npz_payload["a_te_post_s8a"] = eval_a_te_post["features"]["stage8a_readout_features"]
    for pname in probe_names:
        npz_payload[f"probe_{pname}_y"] = eval_probes[pname]["labels"]
        npz_payload[f"probe_{pname}_pred"] = eval_probes[pname]["preds"]
        npz_payload[f"probe_{pname}_ctx"] = eval_probes[pname]["ctx_preds"]
        npz_payload[f"probe_{pname}_s8a"] = eval_probes[pname]["features"]["stage8a_readout_features"]
    np.savez_compressed(cache_path, **npz_payload)

    # WP1: Fit train-only decoders for all 8 internal/readout stages + stage 9 online predictions
    stages_summary: Dict[str, Any] = {}
    per_seed_stages: List[Dict[str, Any]] = [{"seed": int(s)} for s in seeds]
    for k in STAGE_NAMES:
        lin_te_list, lin_tr_list, rbf_te_list = [], [], []
        for bi in range(len(seeds)):
            dec = fit_eval_decoders(
                eval_b_tr["features"][k][bi],
                eval_b_tr["labels"][bi],
                eval_b_te["features"][k][bi],
                eval_b_te["labels"][bi],
                lam=1.0,
            )
            lin_te_list.append(dec["linear_test_acc"])
            lin_tr_list.append(dec["linear_train_acc"])
            rbf_te_list.append(dec["rbf_test_acc"])
            per_seed_stages[bi][k] = {
                "linear_test_acc": round(dec["linear_test_acc"], 4),
                "linear_train_acc": round(dec["linear_train_acc"], 4),
                "rbf_test_acc": round(dec["rbf_test_acc"], 4),
            }
        stages_summary[k] = {
            "dim": int(eval_b_tr["features"][k].shape[-1]),
            "linear_mean": round(float(np.mean(lin_te_list)), 4),
            "linear_ci95": ci95(lin_te_list),
            "linear_train_mean": round(float(np.mean(lin_tr_list)), 4),
            "rbf_mean": round(float(np.mean(rbf_te_list)), 4),
            "rbf_ci95": ci95(rbf_te_list),
            "per_seed_linear": [round(v, 4) for v in lin_te_list],
            "per_seed_rbf": [round(v, 4) for v in rbf_te_list],
        }

    # Stage 9: actual online predictions on identical held-out Task B test trials
    net_b_te = [float(np.mean(eval_b_te["preds"][bi] == eval_b_te["labels"][bi])) for bi in range(len(seeds))]
    net_b_tr = [float(np.mean(eval_b_tr["preds"][bi] == eval_b_tr["labels"][bi])) for bi in range(len(seeds))]
    net_b_oracle = [float(np.mean(eval_b_te_oracle["preds"][bi] == eval_b_te_oracle["labels"][bi])) for bi in range(len(seeds))]
    net_a_pre = [float(np.mean(eval_a_te_pre["preds"][bi] == eval_a_te_pre["labels"][bi])) for bi in range(len(seeds))]
    net_a_post = [float(np.mean(eval_a_te_post["preds"][bi] == eval_a_te_post["labels"][bi])) for bi in range(len(seeds))]
    joint_post = [0.5 * (net_a_post[bi] + net_b_te[bi]) for bi in range(len(seeds))]
    forgetting = [net_a_pre[bi] - net_a_post[bi] for bi in range(len(seeds))]
    ctx_acc_b = [float(np.mean(eval_b_te["ctx_preds"][bi] == eval_b_te["ctx_true"][bi])) for bi in range(len(seeds))]
    ctx_acc_a = [float(np.mean(eval_a_te_post["ctx_preds"][bi] == eval_a_te_post["ctx_true"][bi])) for bi in range(len(seeds))]

    stages_summary["stage9_online_predictions"] = {
        "dim": 1,
        "online_test_mean": round(float(np.mean(net_b_te)), 4),
        "online_test_ci95": ci95(net_b_te),
        "online_train_mean": round(float(np.mean(net_b_tr)), 4),
        "online_oracle_test_mean": round(float(np.mean(net_b_oracle)), 4),
        "per_seed_online_test": [round(v, 4) for v in net_b_te],
    }

    for bi in range(len(seeds)):
        per_seed_stages[bi]["stage9_online_predictions"] = {
            "online_test_acc": round(net_b_te[bi], 4),
            "online_train_acc": round(net_b_tr[bi], 4),
            "online_oracle_test_acc": round(net_b_oracle[bi], 4),
            "task_a_pre_acc": round(net_a_pre[bi], 4),
            "task_a_post_acc": round(net_a_post[bi], 4),
            "joint_acc": round(joint_post[bi], 4),
            "forgetting": round(forgetting[bi], 4),
            "ctx_acc_b": round(ctx_acc_b[bi], 4),
            "ctx_acc_a": round(ctx_acc_a[bi], 4),
        }

    # WP4: Dendrite -> Soma -> AIS -> Spike bottleneck losses (per seed, linear and RBF)
    s3_lin = stages_summary["stage3_dendritic_voltage"]["per_seed_linear"]
    s4_lin = stages_summary["stage4_somatic_voltage"]["per_seed_linear"]
    s5_lin = stages_summary["stage5_ais_voltage"]["per_seed_linear"]
    s6_lin = stages_summary["stage6_output_spike_count"]["per_seed_linear"]
    s7_lin = stages_summary["stage7_output_spike_timing"]["per_seed_linear"]
    s8a_lin = stages_summary["stage8a_readout_features"]["per_seed_linear"]

    d_to_s = [s3_lin[i] - s4_lin[i] for i in range(len(seeds))]
    s_to_a = [s4_lin[i] - s5_lin[i] for i in range(len(seeds))]
    d_to_a = [s3_lin[i] - s5_lin[i] for i in range(len(seeds))]
    a_to_cnt = [s5_lin[i] - s6_lin[i] for i in range(len(seeds))]
    a_to_tim = [s5_lin[i] - s7_lin[i] for i in range(len(seeds))]
    d_to_tim = [s3_lin[i] - s7_lin[i] for i in range(len(seeds))]
    feat_to_online = [s8a_lin[i] - net_b_te[i] for i in range(len(seeds))]

    # Silent-trial and spike-count diagnostics on Task B test
    silent_rates, tie_rates, mean_spk_u0, mean_spk_u1 = [], [], [], []
    for bi in range(len(seeds)):
        cnts = eval_b_te["features"]["stage6_output_spike_count"][bi]  # [N, 2]
        silent_rates.append(float(np.mean((cnts[:, 0] == 0.0) & (cnts[:, 1] == 0.0))))
        tie_rates.append(float(np.mean((cnts[:, 0] == cnts[:, 1]) & (cnts[:, 0] > 0.0))))
        mean_spk_u0.append(float(np.mean(cnts[:, 0])))
        mean_spk_u1.append(float(np.mean(cnts[:, 1])))

    elapsed_s = round(time.perf_counter() - t0, 2)

    wp1_rec = {
        "condition": cname,
        "pair": pair_id,
        "cohort": cohort_tag,
        "seeds": seeds,
        "elapsed_s": elapsed_s,
        "task_summary": {
            "task_b_test_mean": round(float(np.mean(net_b_te)), 4),
            "task_b_test_ci95": ci95(net_b_te),
            "task_a_pre_mean": round(float(np.mean(net_a_pre)), 4),
            "task_a_post_mean": round(float(np.mean(net_a_post)), 4),
            "joint_mean": round(float(np.mean(joint_post)), 4),
            "joint_ci95": ci95(joint_post),
            "forgetting_mean": round(float(np.mean(forgetting)), 4),
            "forgetting_ci95": ci95(forgetting),
            "ctx_acc_b_mean": round(float(np.mean(ctx_acc_b)), 4),
            "ctx_acc_a_mean": round(float(np.mean(ctx_acc_a)), 4),
            "oracle_minus_inferred_b_mean": round(float(np.mean([net_b_oracle[i] - net_b_te[i] for i in range(len(seeds))])), 4),
        },
        "stages": stages_summary,
        "per_seed": per_seed_stages,
    }

    wp4_rec = {
        "condition": cname,
        "pair": pair_id,
        "cohort": cohort_tag,
        "seeds": seeds,
        "ais_mode": cfg.ais_mode,
        "dend_to_soma_loss_mean": round(float(np.mean(d_to_s)), 4),
        "dend_to_soma_loss_ci95": ci95(d_to_s),
        "soma_to_ais_loss_mean": round(float(np.mean(s_to_a)), 4),
        "soma_to_ais_loss_ci95": ci95(s_to_a),
        "dend_to_ais_loss_mean": round(float(np.mean(d_to_a)), 4),
        "dend_to_ais_loss_ci95": ci95(d_to_a),
        "ais_to_spike_count_loss_mean": round(float(np.mean(a_to_cnt)), 4),
        "ais_to_spike_count_loss_ci95": ci95(a_to_cnt),
        "ais_to_spike_timing_loss_mean": round(float(np.mean(a_to_tim)), 4),
        "ais_to_spike_timing_loss_ci95": ci95(a_to_tim),
        "dend_to_spike_timing_loss_mean": round(float(np.mean(d_to_tim)), 4),
        "dend_to_spike_timing_loss_ci95": ci95(d_to_tim),
        "readout_feat_to_online_gap_mean": round(float(np.mean(feat_to_online)), 4),
        "readout_feat_to_online_gap_ci95": ci95(feat_to_online),
        "silent_trial_rate_mean": round(float(np.mean(silent_rates)), 4),
        "nonzero_tie_rate_mean": round(float(np.mean(tie_rates)), 4),
        "mean_spikes_u0": round(float(np.mean(mean_spk_u0)), 3),
        "mean_spikes_u1": round(float(np.mean(mean_spk_u1)), 3),
        "per_seed": [
            {
                "seed": int(seeds[i]),
                "dend_to_soma_loss": round(d_to_s[i], 4),
                "soma_to_ais_loss": round(s_to_a[i], 4),
                "dend_to_ais_loss": round(d_to_a[i], 4),
                "ais_to_spike_timing_loss": round(a_to_tim[i], 4),
                "dend_to_spike_timing_loss": round(d_to_tim[i], 4),
                "readout_feat_to_online_gap": round(feat_to_online[i], 4),
                "silent_trial_rate": round(silent_rates[i], 4),
            }
            for i in range(len(seeds))
        ],
    }

    del net, eval_b_tr, eval_b_te, eval_b_te_oracle, eval_a_tr_pre, eval_a_te_pre, eval_a_tr_post, eval_a_te_post, eval_probes, eval_unknown
    gc.collect()
    return wp1_rec, wp4_rec


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=["primary", "replication"], choices=["primary", "replication"])
    parser.add_argument("--min-ram-gb", type=float, default=1.5)
    parser.add_argument("--smoke", action="store_true", help="Run 1 seed on P3H_minimal_na only for quick verification")
    args = parser.parse_args()

    cfgs = build_configs()
    t_all = time.perf_counter()

    # Load existing checkpoints if resuming
    wp1_data: Dict[str, Any] = {}
    wp4_data: Dict[str, Any] = {}
    if not args.smoke and OUT_WP1.exists():
        wp1_data = json.loads(OUT_WP1.read_text(encoding="utf-8"))
    if not args.smoke and OUT_WP4.exists():
        wp4_data = json.loads(OUT_WP4.read_text(encoding="utf-8"))

    wp1_data.setdefault("phase", "5C.9")
    wp1_data.setdefault("work_package", "WP1_9_stage_temporal_information_trace")
    wp1_data.setdefault("baseline_commit", "814c279b55a041c65a6de7c749a7b7d7bb68c53a")
    wp1_data.setdefault("decoder_protocol", "Standardized L2-regularized linear Ridge (lam=1.0) and RBF-kernel Ridge (gamma=1/d, lam=1.0), fitted strictly on Task B train split (60 trials) and scored on identical held-out Task B test split (40 trials), zero test leakage.")
    wp1_data.setdefault("seed_governance", {
        "primary_dev_seeds": SEEDS_PRIMARY,
        "replication_dev_seeds": SEEDS_REPLICATION,
        "locked_confirmation_seeds_untouched": "901-910",
        "prior_dev_seeds_excluded": "401-405,501-510,701-710,801-805,811-815,821-825,831-835,2841-2845,2851-2860,2861-2870,4101-4115",
        "repo_grep_verified_unused": True,
    })
    wp1_data.setdefault("environment", {"python": platform.python_version(), "torch": torch.__version__, "precision": "cpu_float64", "torch_threads": 1})
    wp1_data.setdefault("cohorts", {})

    wp4_data.setdefault("phase", "5C.9")
    wp4_data.setdefault("work_package", "WP4_dendrite_soma_ais_bottleneck_tracking")
    wp4_data.setdefault("baseline_commit", "814c279b55a041c65a6de7c749a7b7d7bb68c53a")
    wp4_data.setdefault("cohorts", {})

    if args.smoke:
        pair_id, cfg = cfgs["P3H_minimal_na_nmdaOff_learned"]
        w1, w4 = run_condition_trace("P3H_minimal_na_nmdaOff_learned", pair_id, cfg, [2871], "smoke")
        print(json.dumps({"wp1_stages": {k: v.get("linear_mean", v.get("online_test_mean")) for k, v in w1["stages"].items()}, "wp4": {k: v for k, v in w4.items() if k != "per_seed"}}, indent=2))
        return

    cohort_map = {"primary": SEEDS_PRIMARY, "replication": SEEDS_REPLICATION}
    for cohort_tag in args.cohorts:
        seeds = cohort_map[cohort_tag]
        wp1_data["cohorts"].setdefault(cohort_tag, {})
        wp4_data["cohorts"].setdefault(cohort_tag, {})
        for cname in CONDITION_ORDER:
            cache_path = CACHE_DIR / f"{cohort_tag}_{cname}.npz"
            if cname in wp1_data["cohorts"][cohort_tag] and cname in wp4_data["cohorts"][cohort_tag] and cache_path.exists():
                log(f"SKIP {cohort_tag}/{cname} (already checkpointed)")
                continue
            wait_for_ram(args.min_ram_gb)
            pair_id, cfg = cfgs[cname]
            log(f"START {cohort_tag}/{cname} (seeds {seeds[0]}..{seeds[-1]}, RAM={free_ram_gb():.2f} GB)")
            w1, w4 = run_condition_trace(cname, pair_id, cfg, seeds, cohort_tag)
            wp1_data["cohorts"][cohort_tag][cname] = w1
            wp4_data["cohorts"][cohort_tag][cname] = w4
            wp1_data["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
            wp4_data["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
            save_json(OUT_WP1, wp1_data)
            save_json(OUT_WP4, wp4_data)
            st = w1["stages"]
            log(
                f"DONE {cohort_tag}/{cname} ({w1['elapsed_s']}s) | "
                f"S3_dend={st['stage3_dendritic_voltage']['linear_mean']:.3f} "
                f"S4_soma={st['stage4_somatic_voltage']['linear_mean']:.3f} "
                f"S5_ais={st['stage5_ais_voltage']['linear_mean']:.3f} "
                f"S6_cnt={st['stage6_output_spike_count']['linear_mean']:.3f} "
                f"S7_tim={st['stage7_output_spike_timing']['linear_mean']:.3f} "
                f"S8a_feat={st['stage8a_readout_features']['linear_mean']:.3f} "
                f"S9_onl={st['stage9_online_predictions']['online_test_mean']:.3f} | "
                f"AIS_loss={w4['dend_to_ais_loss_mean']:+.3f} RO_gap={w4['readout_feat_to_online_gap_mean']:+.3f}"
            )
    log(f"ALL WP1/WP4 COMPLETE in {round(time.perf_counter() - t_all, 2)}s")


if __name__ == "__main__":
    main()
