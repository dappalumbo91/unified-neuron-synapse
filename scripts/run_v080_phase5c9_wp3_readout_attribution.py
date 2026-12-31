"""Phase 5C.9 WP3: Readout Attribution (Why Online Learning Underuses Available Information).

Strictly keeps features fixed (24-D readout_feat) and treats the train-fitted diagnostic
linear decoder as an upper-bound-style probe, NOT a model improvement. No alternative
readout or learning rule is added to the model.

Measures per condition & cohort:
  1. Online readout vs train-fitted diagnostic linear readout (lam=1.0, plus 0.1 and 10.0
     sensitivity, and 5-fold train CV) on identical Task B features.
  2. Held-out generalization (train-test gap for online vs diagnostic).
  3. Unseen combinations and context shifts (unknown_trials, delayed/noisy timing shifts,
     and unseen channel combinations) for both frozen online readout and train-fitted
     diagnostic probe (zero shift leakage).
  4. Retention and forgetting attribution (Task A pre-B vs post-B online accuracy vs
     diagnostic linear decodability of Task A pre-B and post-B features, separating
     upstream representation drift from readout/context interference).
  5. Timing vs count weight usage: online ro_W effective decision vector vs diagnostic
     decision vector across semantic feature groups (spike_count, soma_voltage,
     dend_early, dend_late, spike_early_late), including L2 weight share, test-set
     logit-contribution share, signed margin contribution, cosine alignment, and
     causal feature-group ablation of the frozen online readout.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c9_wp1_trace_and_ais import (
    CACHE_DIR,
    CONDITION_ORDER,
    ci95,
    fit_eval_decoders,
    save_json,
)

OUT_WP3 = Path("docs/validation/V0_8_0_PHASE5C9_WP3_READOUT_ATTRIBUTION.json")

# Exact 24-D readout_feat layout for two_window_dend (all 6 canonical conditions)
FEATURE_GROUPS: Dict[str, List[int]] = {
    "spike_count": [0, 1],
    "soma_voltage": [2, 3],
    "dend_early": [4, 5, 6, 7, 8, 9, 10, 11],
    "dend_late": [12, 13, 14, 15, 16, 17, 18, 19],
    "spike_early_late": [20, 21, 22, 23],
}

AGG_GROUPS: Dict[str, List[int]] = {
    "count_only": [0, 1],
    "soma_only": [2, 3],
    "dend_temporal": list(range(4, 20)),
    "spike_timing_windows": [20, 21, 22, 23],
    "all_temporal": list(range(4, 24)),
}


def kfold_cv_linear(X: np.ndarray, y: np.ndarray, k: int = 5, lam: float = 1.0) -> float:
    """Deterministic contiguous k-fold CV on training split only (zero test leakage)."""
    n = X.shape[0]
    fold_size = n // k
    accs: List[float] = []
    for fi in range(k):
        lo = fi * fold_size
        hi = n if fi == k - 1 else (fi + 1) * fold_size
        val_mask = np.zeros(n, dtype=bool)
        val_mask[lo:hi] = True
        dec = fit_eval_decoders(X[~val_mask], y[~val_mask], X[val_mask], y[val_mask], lam=lam)
        accs.append(dec["linear_test_acc"])
    return float(np.mean(accs))


def predict_linear_probe(dec: Dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Z = (X - dec["mu"].reshape(1, -1)) / dec["sd"].reshape(1, -1)
    scores = Z @ dec["w_lin"] + dec["b_lin"]
    preds = (scores >= 0.0).astype(int)
    return preds, scores


def safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def analyze_condition_wp3(cohort: str, cname: str) -> Dict[str, Any]:
    cache_path = CACHE_DIR / f"{cohort}_{cname}.npz"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing WP1 cache: {cache_path}")
    d = np.load(cache_path)
    seeds = [int(s) for s in d["seeds"].tolist()]
    n_seeds = len(seeds)

    X_b_tr = d["b_tr_stage8a_readout_features"]  # [S, 60, 24]
    y_b_tr = d["b_tr_y"]
    p_b_tr = d["b_tr_pred"]

    X_b_te = d["b_te_stage8a_readout_features"]  # [S, 40, 24]
    y_b_te = d["b_te_y"]
    p_b_te = d["b_te_pred"]
    p_b_ora = d["b_te_oracle_pred"]
    ctx_b_te = d["b_te_ctx"]

    ro_W_post = d["ro_W_post"]  # [S, num_ctx, 2, 24]
    ro_b_post = d["ro_b_post"]  # [S, num_ctx, 2]

    # 1) Online vs diagnostic linear readout on Task B
    onl_tr_l, onl_te_l, onl_ora_l = [], [], []
    diag_tr_l, diag_te_l, diag_cv_l = [], [], []
    diag_te_lam01_l, diag_te_lam10_l = [], []
    gap_te_l, gap_tr_l = [], []
    onl_gen_gap_l, diag_gen_gap_l = [], []
    diag_models: List[Dict[str, Any]] = []

    for bi in range(n_seeds):
        onl_tr = float(np.mean(p_b_tr[bi] == y_b_tr[bi]))
        onl_te = float(np.mean(p_b_te[bi] == y_b_te[bi]))
        onl_ora = float(np.mean(p_b_ora[bi] == y_b_te[bi]))
        dec = fit_eval_decoders(X_b_tr[bi], y_b_tr[bi], X_b_te[bi], y_b_te[bi], lam=1.0)
        dec01 = fit_eval_decoders(X_b_tr[bi], y_b_tr[bi], X_b_te[bi], y_b_te[bi], lam=0.1)
        dec10 = fit_eval_decoders(X_b_tr[bi], y_b_tr[bi], X_b_te[bi], y_b_te[bi], lam=10.0)
        cv5 = kfold_cv_linear(X_b_tr[bi], y_b_tr[bi], k=5, lam=1.0)
        diag_models.append(dec)

        onl_tr_l.append(onl_tr)
        onl_te_l.append(onl_te)
        onl_ora_l.append(onl_ora)
        diag_tr_l.append(dec["linear_train_acc"])
        diag_te_l.append(dec["linear_test_acc"])
        diag_cv_l.append(cv5)
        diag_te_lam01_l.append(dec01["linear_test_acc"])
        diag_te_lam10_l.append(dec10["linear_test_acc"])
        gap_te_l.append(dec["linear_test_acc"] - onl_te)
        gap_tr_l.append(dec["linear_train_acc"] - onl_tr)
        onl_gen_gap_l.append(onl_tr - onl_te)
        diag_gen_gap_l.append(dec["linear_train_acc"] - dec["linear_test_acc"])

    # 2) Unseen combinations & context shifts (strictly frozen online & train-fitted diagnostic)
    probe_keys = sorted({k[len("probe_"):-len("_y")] for k in d.files if k.startswith("probe_") and k.endswith("_y")})
    shift_results: Dict[str, Any] = {}
    for pname in probe_keys:
        py = d[f"probe_{pname}_y"]
        pp = d[f"probe_{pname}_pred"]
        pc = d[f"probe_{pname}_ctx"]
        px = d[f"probe_{pname}_s8a"]
        onl_p, diag_p, gap_p, ctx1_rate, pred1_rate = [], [], [], [], []
        for bi in range(n_seeds):
            oa = float(np.mean(pp[bi] == py[bi]))
            dp, _ = predict_linear_probe(diag_models[bi], px[bi])
            da = float(np.mean(dp == py[bi]))
            onl_p.append(oa)
            diag_p.append(da)
            gap_p.append(da - oa)
            ctx1_rate.append(float(np.mean(pc[bi] == 1)))
            pred1_rate.append(float(np.mean(pp[bi] == 1)))
        shift_results[pname] = {
            "online_acc_mean": round(float(np.mean(onl_p)), 4),
            "online_acc_ci95": ci95(onl_p),
            "diagnostic_acc_mean": round(float(np.mean(diag_p)), 4),
            "diagnostic_acc_ci95": ci95(diag_p),
            "diag_minus_online_mean": round(float(np.mean(gap_p)), 4),
            "diag_minus_online_ci95": ci95(gap_p),
            "inferred_ctx1_rate_mean": round(float(np.mean(ctx1_rate)), 4),
            "online_pred1_rate_mean": round(float(np.mean(pred1_rate)), 4),
        }

    # Built-in unknown_trials probe
    unk_y, unk_p, unk_c, unk_x = d["unk_y"], d["unk_pred"], d["unk_ctx"], d["unk_feat"]
    unk_onl, unk_diag, unk_gap, unk_ctx1 = [], [], [], []
    for bi in range(n_seeds):
        oa = float(np.mean(unk_p[bi] == unk_y[bi]))
        dp, _ = predict_linear_probe(diag_models[bi], unk_x[bi])
        da = float(np.mean(dp == unk_y[bi]))
        unk_onl.append(oa)
        unk_diag.append(da)
        unk_gap.append(da - oa)
        unk_ctx1.append(float(np.mean(unk_c[bi] == 1)))
    shift_results["unknown_context_trials"] = {
        "online_acc_mean": round(float(np.mean(unk_onl)), 4),
        "online_acc_ci95": ci95(unk_onl),
        "diagnostic_acc_mean": round(float(np.mean(unk_diag)), 4),
        "diagnostic_acc_ci95": ci95(unk_diag),
        "diag_minus_online_mean": round(float(np.mean(unk_gap)), 4),
        "diag_minus_online_ci95": ci95(unk_gap),
        "inferred_ctx1_rate_mean": round(float(np.mean(unk_ctx1)), 4),
    }

    # 3) Retention & forgetting attribution (Task A pre-B vs post-B)
    a_onl_pre, a_onl_post, a_fgt = [], [], []
    a_diag_pre, a_diag_post, a_rep_drift, a_ro_ret_gap, a_ctx0_post = [], [], [], [], []
    for bi in range(n_seeds):
        op_pre = float(np.mean(d["a_te_pre_pred"][bi] == d["a_te_pre_y"][bi]))
        op_post = float(np.mean(d["a_te_post_pred"][bi] == d["a_te_post_y"][bi]))
        dec_pre = fit_eval_decoders(d["a_tr_pre_s8a"][bi], d["a_tr_pre_y"][bi], d["a_te_pre_s8a"][bi], d["a_te_pre_y"][bi], lam=1.0)
        dec_post = fit_eval_decoders(d["a_tr_post_s8a"][bi], d["a_tr_post_y"][bi], d["a_te_post_s8a"][bi], d["a_te_post_y"][bi], lam=1.0)
        a_onl_pre.append(op_pre)
        a_onl_post.append(op_post)
        a_fgt.append(op_pre - op_post)
        a_diag_pre.append(dec_pre["linear_test_acc"])
        a_diag_post.append(dec_post["linear_test_acc"])
        a_rep_drift.append(dec_pre["linear_test_acc"] - dec_post["linear_test_acc"])
        a_ro_ret_gap.append(dec_post["linear_test_acc"] - op_post)
        a_ctx0_post.append(float(np.mean(d["a_te_post_ctx"][bi] == 0)))

    retention_attr = {
        "online_task_a_pre_mean": round(float(np.mean(a_onl_pre)), 4),
        "online_task_a_post_mean": round(float(np.mean(a_onl_post)), 4),
        "online_forgetting_mean": round(float(np.mean(a_fgt)), 4),
        "online_forgetting_ci95": ci95(a_fgt),
        "diag_task_a_pre_mean": round(float(np.mean(a_diag_pre)), 4),
        "diag_task_a_post_mean": round(float(np.mean(a_diag_post)), 4),
        "upstream_representation_drift_mean": round(float(np.mean(a_rep_drift)), 4),
        "upstream_representation_drift_ci95": ci95(a_rep_drift),
        "post_b_task_a_readout_underuse_gap_mean": round(float(np.mean(a_ro_ret_gap)), 4),
        "post_b_task_a_readout_underuse_gap_ci95": ci95(a_ro_ret_gap),
        "post_b_task_a_ctx0_acc_mean": round(float(np.mean(a_ctx0_post)), 4),
    }

    # 4) Timing vs count weight usage (online ro_W vs diagnostic w_diag) & causal group ablation
    all_group_maps = {**FEATURE_GROUPS, **AGG_GROUPS}
    onl_l2_share: Dict[str, List[float]] = {g: [] for g in all_group_maps}
    diag_l2_share: Dict[str, List[float]] = {g: [] for g in all_group_maps}
    onl_contrib_share: Dict[str, List[float]] = {g: [] for g in FEATURE_GROUPS}
    diag_contrib_share: Dict[str, List[float]] = {g: [] for g in FEATURE_GROUPS}
    onl_signed_margin: Dict[str, List[float]] = {g: [] for g in FEATURE_GROUPS}
    diag_signed_margin: Dict[str, List[float]] = {g: [] for g in FEATURE_GROUPS}
    group_cos: Dict[str, List[float]] = {g: [] for g in all_group_maps}
    ablation_drop: Dict[str, List[float]] = {g: [] for g in FEATURE_GROUPS}
    ablation_agg_drop: Dict[str, List[float]] = {g: [] for g in ("count_only", "dend_temporal", "spike_timing_windows", "all_temporal")}

    overall_cos, norm_ratio, onl_norm_l, diag_norm_l = [], [], [], []
    onl_margin_mean, diag_margin_mean = [], []
    ctx1_head_match_acc = []

    for bi in range(n_seeds):
        # Online effective decision vector for Task B context head (m=1): w_diff = W[1] - W[0]
        W1 = ro_W_post[bi, 1]  # [2, 24]
        b1 = ro_b_post[bi, 1]  # [2]
        w_onl = W1[1] - W1[0]  # [24]
        b_onl = float(b1[1] - b1[0])

        dec = diag_models[bi]
        w_diag_raw = dec["w_lin"] / dec["sd"]  # [24] in raw readout_feat coordinates
        b_diag_raw = float(dec["b_lin"] - np.dot(dec["w_lin"], dec["mu"] / dec["sd"]))

        no = float(np.linalg.norm(w_onl))
        nd = float(np.linalg.norm(w_diag_raw))
        onl_norm_l.append(no)
        diag_norm_l.append(nd)
        norm_ratio.append(no / max(1e-12, nd))
        overall_cos.append(safe_cos(w_onl, w_diag_raw))

        X = X_b_te[bi]  # [40, 24]
        s_y = np.where(y_b_te[bi] == 1, 1.0, -1.0)
        onl_scores = X @ w_onl + b_onl
        diag_scores = X @ w_diag_raw + b_diag_raw
        onl_margin_mean.append(float(np.mean(s_y * onl_scores)))
        diag_margin_mean.append(float(np.mean(s_y * diag_scores)))
        base_head1_acc = float(np.mean((onl_scores >= 0.0).astype(int) == y_b_te[bi]))
        ctx1_head_match_acc.append(base_head1_acc)

        # L2 weight-norm share and cosine alignment per group
        for gname, idxs in all_group_maps.items():
            onl_l2_share[gname].append(float(np.sum(w_onl[idxs] ** 2) / max(1e-12, no ** 2)))
            diag_l2_share[gname].append(float(np.sum(w_diag_raw[idxs] ** 2) / max(1e-12, nd ** 2)))
            group_cos[gname].append(safe_cos(w_onl[idxs], w_diag_raw[idxs]))

        # Test-set logit contribution share & signed margin across the 5 disjoint groups
        onl_abs_g = {}
        diag_abs_g = {}
        for gname, idxs in FEATURE_GROUPS.items():
            c_onl = X[:, idxs] @ w_onl[idxs]
            c_diag = X[:, idxs] @ w_diag_raw[idxs]
            onl_abs_g[gname] = float(np.mean(np.abs(c_onl)))
            diag_abs_g[gname] = float(np.mean(np.abs(c_diag)))
            onl_signed_margin[gname].append(float(np.mean(s_y * c_onl)))
            diag_signed_margin[gname].append(float(np.mean(s_y * c_diag)))
        tot_onl_abs = max(1e-12, sum(onl_abs_g.values()))
        tot_diag_abs = max(1e-12, sum(diag_abs_g.values()))
        for gname in FEATURE_GROUPS:
            onl_contrib_share[gname].append(onl_abs_g[gname] / tot_onl_abs)
            diag_contrib_share[gname].append(diag_abs_g[gname] / tot_diag_abs)

        # Causal feature-group ablation of the frozen online head (zero out group in X, no retrain)
        for gname, idxs in FEATURE_GROUPS.items():
            X_ab = X.copy()
            X_ab[:, idxs] = 0.0
            acc_ab = float(np.mean(((X_ab @ w_onl + b_onl) >= 0.0).astype(int) == y_b_te[bi]))
            ablation_drop[gname].append(base_head1_acc - acc_ab)
        for gname in ("count_only", "dend_temporal", "spike_timing_windows", "all_temporal"):
            X_ab = X.copy()
            X_ab[:, AGG_GROUPS[gname]] = 0.0
            acc_ab = float(np.mean(((X_ab @ w_onl + b_onl) >= 0.0).astype(int) == y_b_te[bi]))
            ablation_agg_drop[gname].append(base_head1_acc - acc_ab)

    weight_usage = {
        "overall_cosine_online_vs_diag_mean": round(float(np.mean(overall_cos)), 4),
        "overall_cosine_ci95": ci95(overall_cos),
        "online_w_l2_norm_mean": round(float(np.mean(onl_norm_l)), 4),
        "diag_w_l2_norm_mean": round(float(np.mean(diag_norm_l)), 4),
        "online_to_diag_norm_ratio_mean": round(float(np.mean(norm_ratio)), 4),
        "online_test_margin_mean": round(float(np.mean(onl_margin_mean)), 4),
        "diag_test_margin_mean": round(float(np.mean(diag_margin_mean)), 4),
        "ctx1_head_test_acc_mean": round(float(np.mean(ctx1_head_match_acc)), 4),
        "disjoint_groups": {
            g: {
                "indices": FEATURE_GROUPS[g],
                "online_l2_energy_share": round(float(np.mean(onl_l2_share[g])), 4),
                "diag_l2_energy_share": round(float(np.mean(diag_l2_share[g])), 4),
                "online_logit_contrib_share": round(float(np.mean(onl_contrib_share[g])), 4),
                "diag_logit_contrib_share": round(float(np.mean(diag_contrib_share[g])), 4),
                "online_signed_margin": round(float(np.mean(onl_signed_margin[g])), 4),
                "diag_signed_margin": round(float(np.mean(diag_signed_margin[g])), 4),
                "cosine_online_vs_diag": round(float(np.mean(group_cos[g])), 4),
                "online_ablation_acc_drop": round(float(np.mean(ablation_drop[g])), 4),
            }
            for g in FEATURE_GROUPS
        },
        "aggregated_groups": {
            g: {
                "online_l2_energy_share": round(float(np.mean(onl_l2_share[g])), 4),
                "diag_l2_energy_share": round(float(np.mean(diag_l2_share[g])), 4),
                "cosine_online_vs_diag": round(float(np.mean(group_cos[g])), 4),
                **({"online_ablation_acc_drop": round(float(np.mean(ablation_agg_drop[g])), 4)} if g in ablation_agg_drop else {}),
            }
            for g in AGG_GROUPS
        },
    }

    return {
        "condition": cname,
        "cohort": cohort,
        "seeds": seeds,
        "online_vs_diagnostic": {
            "online_train_acc_mean": round(float(np.mean(onl_tr_l)), 4),
            "online_test_acc_mean": round(float(np.mean(onl_te_l)), 4),
            "online_test_acc_ci95": ci95(onl_te_l),
            "online_oracle_test_acc_mean": round(float(np.mean(onl_ora_l)), 4),
            "online_ctx_acc_b_mean": round(float(np.mean(ctx_b_te == 1)), 4),
            "diag_train_acc_mean": round(float(np.mean(diag_tr_l)), 4),
            "diag_cv5_acc_mean": round(float(np.mean(diag_cv_l)), 4),
            "diag_test_acc_mean": round(float(np.mean(diag_te_l)), 4),
            "diag_test_acc_ci95": ci95(diag_te_l),
            "diag_test_lam01_mean": round(float(np.mean(diag_te_lam01_l)), 4),
            "diag_test_lam10_mean": round(float(np.mean(diag_te_lam10_l)), 4),
            "readout_underuse_gap_test_mean": round(float(np.mean(gap_te_l)), 4),
            "readout_underuse_gap_test_ci95": ci95(gap_te_l),
            "readout_underuse_gap_positive_seeds": int(sum(1 for v in gap_te_l if v > 0.0)),
            "readout_underuse_gap_train_mean": round(float(np.mean(gap_tr_l)), 4),
            "online_generalization_gap_mean": round(float(np.mean(onl_gen_gap_l)), 4),
            "diag_generalization_gap_mean": round(float(np.mean(diag_gen_gap_l)), 4),
            "per_seed_online_test": [round(v, 4) for v in onl_te_l],
            "per_seed_diag_test": [round(v, 4) for v in diag_te_l],
            "per_seed_gap_test": [round(v, 4) for v in gap_te_l],
        },
        "shift_and_unseen_probes": shift_results,
        "retention_and_forgetting": retention_attr,
        "weight_usage": weight_usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=["primary", "replication"], choices=["primary", "replication"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "phase": "5C.9",
        "work_package": "WP3_readout_attribution",
        "baseline_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "note": "Diagnostic linear readout is an upper-bound-style attribution probe fitted strictly on Task B (or Task A) training splits; no alternative readout or learning rule was built.",
        "environment": {"python": platform.python_version()},
        "cohorts": {},
    }
    for cohort in args.cohorts:
        payload["cohorts"][cohort] = {}
        for cname in CONDITION_ORDER:
            rec = analyze_condition_wp3(cohort, cname)
            payload["cohorts"][cohort][cname] = rec
            ovd = rec["online_vs_diagnostic"]
            wu = rec["weight_usage"]
            print(
                f"WP3 {cohort:11s}/{cname:32s} | "
                f"onl={ovd['online_test_acc_mean']:.3f} diag={ovd['diag_test_acc_mean']:.3f} "
                f"gap={ovd['readout_underuse_gap_test_mean']:+.3f} ({ovd['readout_underuse_gap_positive_seeds']}/{len(rec['seeds'])}) | "
                f"cos={wu['overall_cosine_online_vs_diag_mean']:.3f} "
                f"cnt_share={wu['aggregated_groups']['count_only']['online_l2_energy_share']:.2f}/{wu['aggregated_groups']['count_only']['diag_l2_energy_share']:.2f} "
                f"temp_share={wu['aggregated_groups']['all_temporal']['online_l2_energy_share']:.2f}/{wu['aggregated_groups']['all_temporal']['diag_l2_energy_share']:.2f}",
                flush=True,
            )
    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    save_json(OUT_WP3, payload)
    print(f"Saved {OUT_WP3} in {payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
