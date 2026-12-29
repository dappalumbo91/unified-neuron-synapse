#!/usr/bin/env python3
"""v0.8.0 Phase 4B: Supplementary 16-Parameter Linear Baseline Audit.

Implements the frozen protocol in:
    docs/validation/V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_PROTOCOL.md

Reuses Phase 4 and v0.7.0 utilities by import without modifying them.
Checkpoints results JSON after every condition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse.network.integrated_core import IntegratedLearningNetwork
from run_v070_caps_3_5_6_7 import (
    _count_features_4,
    count_params,
    summarize,
)
from run_v080_phase4_generalization import (
    CANDIDATE_SPECS,
    OOD_ORDER,
    _build_cap6_config,
    _make_cap6_splits,
    _run_trial_with_optional_rate_norm,
)

PROTOCOL_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_PROTOCOL.md"
RESULTS_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_RESULTS.json"
PHASE4_RESULTS_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE4_GENERALIZATION_RESULTS.json"

DEV_SEEDS = [401, 402, 403, 404, 405]
CONFIRM_SEEDS = [501, 502, 503, 504, 505, 506, 507, 508, 509, 510]

CONDITION_ORDER = [
    "ParamMatched_Linear_8p",
    "ParamMatched_Linear_16p_RepMatched",
    "ParamMatched_Linear_16p_RepMatched_RateNorm",
    "ParamMatched_Linear_16p_Unexpanded_TwoWindow",
    "Conv_GRU_230p_MeanPool_Audited",
    "Conv_GRU_230p",
    "B0_Integrated_Core_A5",
    "C_RateNorm",
    "Comb_BC_Redundant_RateNorm",
]

CONDITION_META: Dict[str, Dict[str, Any]] = {
    "ParamMatched_Linear_8p": {
        "kind": "linear_8p",
        "trainable_params": 8,
        "total_params": 8,
        "directed_edges": 8,
        "biases": 0,
        "extra_state": "0",
    },
    "ParamMatched_Linear_16p_RepMatched": {
        "kind": "linear_16p_rep",
        "trainable_params": 16,
        "total_params": 16,
        "directed_edges": 16,
        "biases": 0,
        "extra_state": "0",
    },
    "ParamMatched_Linear_16p_RepMatched_RateNorm": {
        "kind": "linear_16p_rep_rn",
        "trainable_params": 16,
        "total_params": 16,
        "directed_edges": 16,
        "biases": 0,
        "extra_state": "1 scalar (r_ref from tr only)",
    },
    "ParamMatched_Linear_16p_Unexpanded_TwoWindow": {
        "kind": "linear_16p_unexp",
        "trainable_params": 16,
        "total_params": 16,
        "directed_edges": 16,
        "biases": 0,
        "extra_state": "0",
    },
    "Conv_GRU_230p_MeanPool_Audited": {
        "kind": "gru_audited",
        "trainable_params": 230,
        "total_params": 230,
        "directed_edges": 72,
        "biases": 38,
        "extra_state": "6 hidden units (mean-pooled)",
    },
    "Conv_GRU_230p": {
        "kind": "gru_legacy",
        "trainable_params": 230,
        "total_params": 230,
        "directed_edges": 72,
        "biases": 38,
        "extra_state": "6 hidden units (h[-1], legacy ref only)",
    },
    "B0_Integrated_Core_A5": {
        "kind": "uan",
        "trainable_params": 8,
        "total_params": 8,
        "directed_edges": 8,
        "biases": 0,
        "extra_state": "0",
    },
    "C_RateNorm": {
        "kind": "uan",
        "trainable_params": 8,
        "total_params": 8,
        "directed_edges": 8,
        "biases": 0,
        "extra_state": "1 scalar (r_ref from tr only)",
    },
    "Comb_BC_Redundant_RateNorm": {
        "kind": "uan",
        "trainable_params": 16,
        "total_params": 16,
        "directed_edges": 16,
        "biases": 0,
        "extra_state": "+8 edge STP/elig states, +2 dendrite states/output, 1 scalar r_ref",
    },
}


def compute_protocol_sha256(path: Path = PROTOCOL_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dual_delay_streams(
    sp: np.ndarray, dt_ms: float = 0.5, delays_ms: Tuple[float, float] = (1.0, 5.0)
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact fixed dual-delay spike streams S_d1 (1.0 ms) and S_d2 (5.0 ms)."""
    T, C = sp.shape
    d1_steps = int(round(delays_ms[0] / dt_ms))
    d2_steps = int(round(delays_ms[1] / dt_ms))
    s_d1 = np.zeros((T, C), dtype=np.float32)
    s_d2 = np.zeros((T, C), dtype=np.float32)
    if d1_steps < T:
        s_d1[d1_steps:, :] = sp[: T - d1_steps, :]
    if d2_steps < T:
        s_d2[d2_steps:, :] = sp[: T - d2_steps, :]
    return s_d1, s_d2


def _rep_matched_features_8(
    trials: List[Tuple[np.ndarray, int]],
    *,
    r_ref: float | None = None,
    dt_ms: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """8-dim linear temporal projection of the fixed dual-delay (1.0 ms, 5.0 ms) streams.

    Features 0..3: full-trial arrival count on fast pathway d1=1.0 ms (steps 0..79).
    Features 4..7: second-half arrival count on slow pathway d2=5.0 ms (steps 40..79, [20, 40 ms)).
    Optional r_ref applies the exact same trial-local divisive gain clip(r_ref/max(sp.sum(),1), 0.5, 1.5).
    """
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for sp, y in trials:
        s_d1, s_d2 = _dual_delay_streams(sp, dt_ms=dt_ms, delays_ms=(1.0, 5.0))
        f_d1 = s_d1.sum(axis=0)        # (4,) all spikes arriving on d1=1.0 ms pathway
        f_d2 = s_d2[40:, :].sum(axis=0)  # (4,) arrivals in [20.0, 40.0 ms) on d2=5.0 ms pathway
        feat = np.concatenate([f_d1, f_d2], axis=0).astype(np.float32)
        if r_ref is not None:
            r_trial = float(sp.sum())
            gain = float(np.clip(r_ref / max(r_trial, 1.0), 0.5, 1.5))
            feat = feat * np.float32(gain)
        xs.append(feat)
        ys.append(int(y))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _unexpanded_two_window_features_8(
    trials: List[Tuple[np.ndarray, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """8-dim linear temporal split on original unexpanded (80, 4) spike trains.

    Features 0..3: early window [0.0, 13.5 ms) (steps 0..26).
    Features 4..7: late window [13.5, 40.0 ms) (steps 27..79).
    """
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for sp, y in trials:
        f_early = sp[:27, :].sum(axis=0)
        f_late = sp[27:, :].sum(axis=0)
        xs.append(np.concatenate([f_early, f_late], axis=0).astype(np.float32))
        ys.append(int(y))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _run_linear_timed(
    tr: List[Tuple[np.ndarray, int]],
    te_id: List[Tuple[np.ndarray, int]],
    ood_map: Dict[str, List[Tuple[np.ndarray, int]]],
    seed: int,
    feat_fn: Callable[[List[Tuple[np.ndarray, int]]], Tuple[np.ndarray, np.ndarray]],
    *,
    epochs: int = 50,
    lr: float = 0.08,
    extra_state: str = "0",
    r_ref: float | None = None,
) -> Dict[str, Any]:
    """Exact mirror of _run_linear_baseline with separate train/inference timing & connectivity audit."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    t_tr0 = time.perf_counter()
    X_tr, y_tr = feat_fn(tr)
    model = nn.Linear(X_tr.shape[1], 2, bias=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    grad_abs_sum = torch.zeros_like(model.weight)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        assert model.weight.grad is not None
        grad_abs_sum += model.weight.grad.detach().abs()
        opt.step()
    train_wall_s = time.perf_counter() - t_tr0

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        X_te, y_te = feat_fn(te_id)
        id_acc = float((model(torch.tensor(X_te)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        ood_accs: Dict[str, float] = {}
        infer_trials = len(te_id)
        for k in OOD_ORDER:
            xe, ye = feat_fn(ood_map[k])
            ood_accs[k] = float((model(torch.tensor(xe)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
            infer_trials += len(ood_map[k])
    infer_wall_s = time.perf_counter() - t_inf0

    mean_ood = float(np.mean([ood_accs[k] for k in OOD_ORDER]))
    n_biases = sum(p.numel() for n, p in model.named_parameters() if "bias" in n)
    return {
        "trainable_params": count_params(model),
        "total_params": count_params(model),
        "directed_edges": int(X_tr.shape[1] * 2),
        "biases": int(n_biases),
        "extra_state": extra_state,
        "r_ref": r_ref,
        "feature_dim": int(X_tr.shape[1]),
        "feature_rank_tr": int(np.linalg.matrix_rank(X_tr)),
        "all_weights_nonzero_grad": bool(torch.all(grad_abs_sum > 0).item()),
        "train_trials": len(tr),
        "train_epochs": epochs,
        "infer_trials": infer_trials,
        "id_acc": id_acc,
        "ood_by_regime": ood_accs,
        "mean_ood_acc": mean_ood,
        "degradation_gap": float(id_acc - mean_ood),
        "train_wall_s": train_wall_s,
        "infer_wall_s": infer_wall_s,
        "infer_ms_per_trial": float(1000.0 * infer_wall_s / infer_trials),
        "wall_s": train_wall_s + infer_wall_s,
        "device": "cpu (1-thread float32)",
    }


def _run_gru_timed(
    tr: List[Tuple[np.ndarray, int]],
    te_id: List[Tuple[np.ndarray, int]],
    ood_map: Dict[str, List[Tuple[np.ndarray, int]]],
    seed: int,
    *,
    mean_pool: bool,
    hidden: int = 6,
    epochs: int = 150,
    lr: float = 0.01,
    extra_state: str = "6 hidden units",
) -> Dict[str, Any]:
    """Exact mirror of Phase 4 audited GRU (mean_pool=True) and legacy GRU (mean_pool=False) with separate timing."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    t_tr0 = time.perf_counter()
    X_tr = np.stack([sp for sp, _ in tr], axis=0).astype(np.float32)
    y_tr = np.asarray([y for _, y in tr], dtype=np.int64)
    in_dim = X_tr.shape[2]

    class GRUClf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(in_dim, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.gru(x)
            feat = out.mean(dim=1) if mean_pool else out[:, -1, :]
            return self.fc(feat)

    model = GRUClf()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(model(xt), yt).backward()
        opt.step()
    train_wall_s = time.perf_counter() - t_tr0

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        X_te = np.stack([sp for sp, _ in te_id], axis=0).astype(np.float32)
        y_te = np.asarray([y for _, y in te_id], dtype=np.int64)
        id_acc = float((model(torch.tensor(X_te)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        ood_accs: Dict[str, float] = {}
        infer_trials = len(te_id)
        for k in OOD_ORDER:
            xe = np.stack([sp for sp, _ in ood_map[k]], axis=0).astype(np.float32)
            ye = np.asarray([y for _, y in ood_map[k]], dtype=np.int64)
            ood_accs[k] = float((model(torch.tensor(xe)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
            infer_trials += len(ood_map[k])
    infer_wall_s = time.perf_counter() - t_inf0

    mean_ood = float(np.mean([ood_accs[k] for k in OOD_ORDER]))
    n_biases = sum(p.numel() for n, p in model.named_parameters() if "bias" in n)
    return {
        "trainable_params": count_params(model),
        "total_params": count_params(model),
        "directed_edges": int(in_dim * hidden * 3),
        "biases": int(n_biases),
        "extra_state": extra_state,
        "train_trials": len(tr),
        "train_epochs": epochs,
        "infer_trials": infer_trials,
        "id_acc": id_acc,
        "ood_by_regime": ood_accs,
        "mean_ood_acc": mean_ood,
        "degradation_gap": float(id_acc - mean_ood),
        "train_wall_s": train_wall_s,
        "infer_wall_s": infer_wall_s,
        "infer_ms_per_trial": float(1000.0 * infer_wall_s / infer_trials),
        "wall_s": train_wall_s + infer_wall_s,
        "device": "cpu (1-thread float32)",
    }


def _eval_one_seed(args: Tuple[str, int]) -> Tuple[int, Dict[str, Any]]:
    cond_name, seed = args
    meta = CONDITION_META[cond_name]
    kind = meta["kind"]
    torch.set_num_threads(1)
    tr, te_id, ood_map = _make_cap6_splits(seed)

    if kind == "linear_8p":
        return seed, _run_linear_timed(
            tr, te_id, ood_map, seed, _count_features_4,
            epochs=50, lr=0.08, extra_state=meta["extra_state"],
        )
    if kind == "linear_16p_rep":
        return seed, _run_linear_timed(
            tr, te_id, ood_map, seed, lambda ds: _rep_matched_features_8(ds, r_ref=None),
            epochs=50, lr=0.08, extra_state=meta["extra_state"],
        )
    if kind == "linear_16p_rep_rn":
        r_ref = float(np.mean([float(sp.sum()) for sp, _ in tr]))
        return seed, _run_linear_timed(
            tr, te_id, ood_map, seed, lambda ds: _rep_matched_features_8(ds, r_ref=r_ref),
            epochs=50, lr=0.08, extra_state=meta["extra_state"], r_ref=r_ref,
        )
    if kind == "linear_16p_unexp":
        return seed, _run_linear_timed(
            tr, te_id, ood_map, seed, _unexpanded_two_window_features_8,
            epochs=50, lr=0.08, extra_state=meta["extra_state"],
        )
    if kind == "gru_audited":
        return seed, _run_gru_timed(
            tr, te_id, ood_map, seed, mean_pool=True, hidden=6, epochs=150, lr=0.01,
            extra_state=meta["extra_state"],
        )
    if kind == "gru_legacy":
        return seed, _run_gru_timed(
            tr, te_id, ood_map, seed, mean_pool=False, hidden=6, epochs=35, lr=0.03,
            extra_state=meta["extra_state"],
        )

    # UAN condition imported from Phase 4 CANDIDATE_SPECS
    spec = CANDIDATE_SPECS[cond_name]
    cfg = _build_cap6_config(
        seed=seed,
        tau_decay_ms=spec["tau_decay_ms"],
        g_bar_nS=spec["g_bar_nS"],
        num_dendrites=spec["num_dendrites"],
        dendrite_routing=spec["dendrite_routing"],
        delays_ms=spec["delays_ms"],
    )
    net = IntegratedLearningNetwork(cfg, device="cpu")
    r_ref = float(np.mean([float(sp.sum()) for sp, _ in tr])) if spec["rate_norm"] else None

    t_tr0 = time.perf_counter()
    for sp, y in tr:
        _run_trial_with_optional_rate_norm(net, sp, target_y=y, learn=True, r_ref=r_ref)
    train_wall_s = time.perf_counter() - t_tr0

    t_inf0 = time.perf_counter()
    id_acc = sum(
        1 for sp, y in te_id
        if _run_trial_with_optional_rate_norm(net, sp, target_y=None, learn=False, r_ref=r_ref) == y
    ) / len(te_id)
    ood_accs: Dict[str, float] = {}
    infer_trials = len(te_id)
    for k in OOD_ORDER:
        ds = ood_map[k]
        ood_accs[k] = sum(
            1 for sp, y in ds
            if _run_trial_with_optional_rate_norm(net, sp, target_y=None, learn=False, r_ref=r_ref) == y
        ) / len(ds)
        infer_trials += len(ds)
    infer_wall_s = time.perf_counter() - t_inf0

    mean_ood = float(np.mean([ood_accs[k] for k in OOD_ORDER]))
    acct = net.accounting().to_dict()
    return seed, {
        "trainable_params": acct["trainable_parameters"],
        "total_params": acct["total_parameters"],
        "directed_edges": acct["directed_edges"],
        "biases": 0,
        "extra_state": spec["extra_state"],
        "r_ref": r_ref,
        "train_trials": len(tr),
        "train_epochs": 1,
        "infer_trials": infer_trials,
        "id_acc": float(id_acc),
        "ood_by_regime": ood_accs,
        "mean_ood_acc": mean_ood,
        "degradation_gap": float(id_acc - mean_ood),
        "train_wall_s": train_wall_s,
        "infer_wall_s": infer_wall_s,
        "infer_ms_per_trial": float(1000.0 * infer_wall_s / infer_trials),
        "wall_s": train_wall_s + infer_wall_s,
        "device": "cpu (1-thread float64)",
    }


def _stat_block(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "sd_pop": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _aggregate_condition(per_seed: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rows = [per_seed[str(s)] for s in sorted(int(k) for k in per_seed.keys())]
    sample = rows[0]
    return {
        "trainable_params": sample["trainable_params"],
        "total_params": sample["total_params"],
        "directed_edges": sample["directed_edges"],
        "biases": sample["biases"],
        "extra_state": sample["extra_state"],
        "device": sample["device"],
        "train_trials": sample["train_trials"],
        "train_epochs": sample["train_epochs"],
        "infer_trials": sample["infer_trials"],
        "id_acc": _stat_block([r["id_acc"] for r in rows]),
        "ood_by_regime": {
            k: _stat_block([r["ood_by_regime"][k] for r in rows]) for k in OOD_ORDER
        },
        "mean_ood_acc": _stat_block([r["mean_ood_acc"] for r in rows]),
        "degradation_gap": _stat_block([r["degradation_gap"] for r in rows]),
        "seeds_ood_ge_080": int(sum(1 for r in rows if r["mean_ood_acc"] >= 0.80)),
        "n_seeds": len(rows),
        "train_wall_s": _stat_block([r["train_wall_s"] for r in rows]),
        "infer_wall_s": _stat_block([r["infer_wall_s"] for r in rows]),
        "infer_ms_per_trial": _stat_block([r["infer_ms_per_trial"] for r in rows]),
        "wall_s": _stat_block([r["wall_s"] for r in rows]),
        "per_seed": per_seed,
    }


def _load_or_init_results() -> Dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    ref_p4: Dict[str, Any] = {}
    if PHASE4_RESULTS_PATH.exists():
        p4 = json.loads(PHASE4_RESULTS_PATH.read_text(encoding="utf-8"))
        ref_p4 = {
            "source_file": "docs/validation/V0_8_0_PHASE4_GENERALIZATION_RESULTS.json",
            "protocol_sha256": p4.get("protocol_sha256"),
            "historical_101_110": {
                k: {
                    "trainable_params": v["trainable_params"],
                    "id_acc_mean": v["id_acc"]["mean"],
                    "mean_ood_acc_mean": v["mean_ood_acc"]["mean"],
                    "degradation_gap_mean": v["degradation_gap"]["mean"],
                }
                for k, v in p4["stages"]["historical"]["conditions"].items()
            },
            "phase4_confirm_301_310": {
                k: {
                    "trainable_params": v["trainable_params"],
                    "id_acc_mean": v["id_acc"]["mean"],
                    "mean_ood_acc_mean": v["mean_ood_acc"]["mean"],
                    "degradation_gap_mean": v["degradation_gap"]["mean"],
                }
                for k, v in p4["stages"]["confirm"]["conditions"].items()
            },
        }
    return {
        "phase": "v0.8.0_phase4b_param_matched_baseline_audit",
        "protocol_file": "docs/validation/V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_PROTOCOL.md",
        "protocol_sha256": compute_protocol_sha256(),
        "precision_mode": "cpu_float64 (UAN) / cpu_float32 1-thread (Linear, GRU)",
        "ood_order": list(OOD_ORDER),
        "reference_phase4_unmodified": ref_p4,
        "stages": {},
    }


def _save_results(data: Dict[str, Any]) -> None:
    tmp = RESULTS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS_PATH)


def run_stage(stage_name: str, seeds: List[int], workers: int) -> None:
    data = _load_or_init_results()
    data["protocol_sha256"] = compute_protocol_sha256()
    stage = data["stages"].setdefault(stage_name, {"seeds": seeds, "conditions": {}})

    for cond_name in CONDITION_ORDER:
        existing = stage["conditions"].get(cond_name)
        if existing and existing.get("n_seeds") == len(seeds):
            print(f"[{stage_name}] SKIP {cond_name} (already complete: {len(seeds)} seeds)", flush=True)
            continue

        t0 = time.perf_counter()
        print(f"[{stage_name}] START {cond_name} ({len(seeds)} seeds, workers={workers})", flush=True)
        tasks = [(cond_name, s) for s in seeds]
        per_seed: Dict[str, Dict[str, Any]] = {}
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
                for s, r in ex.map(_eval_one_seed, tasks):
                    per_seed[str(s)] = r
        else:
            for t in tasks:
                s, r = _eval_one_seed(t)
                per_seed[str(s)] = r

        agg = _aggregate_condition(per_seed)
        stage["conditions"][cond_name] = agg
        _save_results(data)
        elapsed = time.perf_counter() - t0
        print(
            f"[{stage_name}] DONE {cond_name} in {elapsed:.1f}s | "
            f"params={agg['trainable_params']} ID={agg['id_acc']['mean']:.4f} "
            f"rate={agg['ood_by_regime']['rate_scale_1_5x']['mean']:.4f} "
            f"drop={agg['ood_by_regime']['dropout_30pct']['mean']:.4f} "
            f"jit={agg['ood_by_regime']['jitter_4ms']['mean']:.4f} "
            f"OOD={agg['mean_ood_acc']['mean']:.4f} gap={agg['degradation_gap']['mean']:.4f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "confirm", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.stage in ("dev", "all"):
        run_stage("dev", DEV_SEEDS, args.workers)
    if args.stage in ("confirm", "all"):
        run_stage("confirm", CONFIRM_SEEDS, args.workers)


if __name__ == "__main__":
    main()
