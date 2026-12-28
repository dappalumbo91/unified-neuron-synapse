"""v0.7.2 Work Package 3: Retest Capabilities 5, 6, and 7 with Remediated A5 STDP.

Reuses the exact v0.7.0 task definitions, RNG splits, baselines, parameter accounting,
training budgets, and preregistered acceptance thresholds (docs/validation/V0_7_2_VALIDATION_PROTOCOL.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_v070_caps_3_5_6_7 import (
    SEEDS_10,
    UANMicrocircuitClassifier,
    _count_features_4,
    _gen_delayed_assoc_trials,
    _gen_gen_trials,
    _gen_stab_trials,
    _run_gru_baseline,
    _run_linear_baseline,
    _run_mlp_baseline,
    _run_online_torch_stability,
    summarize,
)
from run_v071_wp2_stdp_remediation import run_trial_instrumented


def _run_a5_trial(clf: UANMicrocircuitClassifier, sp: np.ndarray, target_y: int | None, learn: bool, apply_homeo: bool = False) -> int:
    rec = run_trial_instrumented(clf, sp, target_y=target_y, learn=learn, ablation="A5_Combined_A1_A3")
    if apply_homeo and learn and target_y is not None and clf.use_stdp:
        out_counts = rec["out_counts"]
        for oi in (0, 1):
            if out_counts[oi] == 0:
                clf.v_thresh_curr[oi] = max(-54.0, clf.v_thresh_curr[oi] - 0.8)
            elif out_counts[oi] > 3:
                clf.v_thresh_curr[oi] = min(-40.0, clf.v_thresh_curr[oi] + 0.3)
            clf.net.neurons[clf.n_in + oi].cfg = replace(
                clf.net.neurons[clf.n_in + oi].cfg, v_thresh_ais_mV=clf.v_thresh_curr[oi]
            )
    return int(rec["pred"])


# ---------------------------------------------------------------------------
# Cap 5: Associative Learning (25, 50, 100 ms delays)
# ---------------------------------------------------------------------------
def _cap5_a5_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    gaps = [25, 50, 100]
    conds = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP_A5", "ParamMatched_Linear_8p", "Conv_GRU_230p"]
    res: Dict[str, Any] = {c: {"by_gap_ms": {}} for c in conds}

    for g_ms in gaps:
        tr = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5100 + g_ms), 60, gap_ms=float(g_ms))
        va = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5200 + g_ms), 30, gap_ms=float(g_ms))
        te = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5300 + g_ms), 60, gap_ms=float(g_ms))

        for cond, base_cond in [
            ("UAN_Fixed", "UAN_Fixed"),
            ("UAN_STP_Only", "UAN_STP_Only"),
            ("UAN_ThreeFactor_STDP_A5", "UAN_ThreeFactor_STDP"),
        ]:
            t0 = time.perf_counter()
            clf = UANMicrocircuitClassifier(
                n_in=4, condition=base_cond, seed=seed, dt_ms=0.5,
                sequence_mode=False, eta=0.22, tau_e_ms=120.0,
            )
            if clf.use_stdp:
                for sp, y in tr:
                    _run_a5_trial(clf, sp, target_y=y, learn=True)
            val_acc = sum(1 for sp, y in va if _run_a5_trial(clf, sp, None, False) == y) / len(va)
            test_acc = sum(1 for sp, y in te if _run_a5_trial(clf, sp, None, False) == y) / len(te)
            res[cond]["by_gap_ms"][str(g_ms)] = {
                "trainable_params": clf.trainable_params,
                "total_params": clf.total_params,
                "directed_edges": clf.directed_edges,
                "val_acc": val_acc,
                "test_acc": test_acc,
                "wall_s": time.perf_counter() - t0,
                "device": "cpu (1-thread float64)",
            }

        res["ParamMatched_Linear_8p"]["by_gap_ms"][str(g_ms)] = _run_linear_baseline(tr, te, seed, _count_features_4)
        res["Conv_GRU_230p"]["by_gap_ms"][str(g_ms)] = _run_gru_baseline(tr, te, seed, hidden=6)

    return seed, res


def run_cap5_a5(workers: int) -> Dict[str, Any]:
    print(f"[WP3 Cap 5: Associative Learning A5] Running 10 seeds x 3 gaps (workers={workers})...", flush=True)
    conds = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP_A5", "ParamMatched_Linear_8p", "Conv_GRU_230p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s, r in ex.map(_cap5_a5_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
            u = r["UAN_ThreeFactor_STDP_A5"]["by_gap_ms"]
            print(f"  [Cap 5 A5] seed {s}: 25ms={u['25']['test_acc']:.2f} 50ms={u['50']['test_acc']:.2f} 100ms={u['100']['test_acc']:.2f}", flush=True)

    summary = {}
    for c in conds:
        gap_sum = {}
        rel_075 = {}
        wall_tot = 0.0
        for g in ["25", "50", "100"]:
            vals = [per_seed[c][str(s)]["by_gap_ms"][g]["test_acc"] for s in SEEDS_10]
            gap_sum[g] = summarize(vals)
            rel_075[g] = int(sum(1 for v in vals if v >= 0.75))
            wall_tot += sum(per_seed[c][str(s)]["by_gap_ms"][g]["wall_s"] for s in SEEDS_10)
        ex0 = per_seed[c]["101"]["by_gap_ms"]["50"]
        delay_sens = [
            per_seed[c][str(s)]["by_gap_ms"]["25"]["test_acc"] - per_seed[c][str(s)]["by_gap_ms"]["100"]["test_acc"]
            for s in SEEDS_10
        ]
        summary[c] = {
            "trainable_params": ex0["trainable_params"],
            "total_params": ex0["total_params"],
            "directed_edges": ex0["directed_edges"],
            "acc_25ms": gap_sum["25"],
            "acc_50ms": gap_sum["50"],
            "acc_100ms": gap_sum["100"],
            "delay_sensitivity_25_minus_100": summarize(delay_sens),
            "seeds_ge_075": rel_075,
            "total_wall_s_10seeds": float(wall_tot),
            "device": ex0["device"],
            "per_seed": per_seed[c],
        }
    a50 = summary["UAN_ThreeFactor_STDP_A5"]["acc_50ms"]["mean"]
    a100 = summary["UAN_ThreeFactor_STDP_A5"]["acc_100ms"]["mean"]
    passed = bool(a50 >= 0.85 and a100 >= 0.75)
    decision = "Retain" if passed else ("Refine" if (a50 > 0.65 or a100 > 0.65) else "Reject")
    print(f"  [Cap 5 A5] 25ms={summary['UAN_ThreeFactor_STDP_A5']['acc_25ms']['mean']:.3f}, 50ms={a50:.3f}, 100ms={a100:.3f} -> {decision}", flush=True)
    return {
        "capability": "5_associative_learning_A5",
        "preregistered_threshold": "Mean accuracy >= 0.85 at 50 ms AND >= 0.75 at 100 ms",
        "passed": passed,
        "decision": decision,
        "split": {"train": 60, "val": 30, "test": 60, "gaps_ms": [25, 50, 100], "seeds": SEEDS_10},
        "conditions": summary,
    }


# ---------------------------------------------------------------------------
# Cap 6: Generalization (ID + 3 OOD shifts)
# ---------------------------------------------------------------------------
def _cap6_a5_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    tr = _gen_gen_trials(np.random.default_rng(seed + 6100), 80, "clean")
    te_id = _gen_gen_trials(np.random.default_rng(seed + 6300), 60, "clean")
    te_jit = _gen_gen_trials(np.random.default_rng(seed + 6400), 60, "jitter_4ms")
    te_drop = _gen_gen_trials(np.random.default_rng(seed + 6500), 60, "dropout_30pct")
    te_rate = _gen_gen_trials(np.random.default_rng(seed + 6600), 60, "rate_scale_1_5x")
    ood_map = {"jitter_4ms": te_jit, "dropout_30pct": te_drop, "rate_scale_1_5x": te_rate}

    res: Dict[str, Any] = {}
    for cond, base_cond, use_k2 in [
        ("UAN_ThreeFactor_STDP_A5", "UAN_ThreeFactor_STDP", False),
        ("UAN_Full_Compartmental_A5", "UAN_Full_Compartmental", True),
    ]:
        t0 = time.perf_counter()
        clf = UANMicrocircuitClassifier(
            n_in=4, condition=base_cond, seed=seed, dt_ms=0.5,
            sequence_mode=False, eta=0.22, tau_e_ms=120.0, use_k2_v061_profile=use_k2,
        )
        for sp, y in tr:
            _run_a5_trial(clf, sp, target_y=y, learn=True)
        id_acc = sum(1 for sp, y in te_id if _run_a5_trial(clf, sp, None, False) == y) / len(te_id)
        ood_accs = {k: sum(1 for sp, y in ds if _run_a5_trial(clf, sp, None, False) == y) / len(ds) for k, ds in ood_map.items()}
        mean_ood = float(np.mean(list(ood_accs.values())))
        res[cond] = {
            "trainable_params": clf.trainable_params,
            "total_params": clf.total_params,
            "directed_edges": clf.directed_edges,
            "id_acc": id_acc,
            "ood_by_regime": ood_accs,
            "mean_ood_acc": mean_ood,
            "degradation_gap": float(id_acc - mean_ood),
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (1-thread float64)",
        }

    for name, fn in [
        ("ParamMatched_Linear_8p", lambda: _run_linear_baseline(tr, te_id, seed, _count_features_4, extra_sets=ood_map)),
        ("Conv_MLP_130p", lambda: _run_mlp_baseline(tr, te_id, seed, _count_features_4, hidden=18, extra_sets=ood_map)),
        ("Conv_GRU_230p", lambda: _run_gru_baseline(tr, te_id, seed, hidden=6, extra_sets=ood_map)),
    ]:
        r = fn()
        ood_accs = r["extra_evals"]
        mean_ood = float(np.mean(list(ood_accs.values())))
        res[name] = {
            "trainable_params": r["trainable_params"],
            "total_params": r["total_params"],
            "directed_edges": r["directed_edges"],
            "id_acc": r["test_acc"],
            "ood_by_regime": ood_accs,
            "mean_ood_acc": mean_ood,
            "degradation_gap": float(r["test_acc"] - mean_ood),
            "wall_s": r["wall_s"],
            "device": r["device"],
        }
    return seed, res


def run_cap6_a5(workers: int) -> Dict[str, Any]:
    print(f"[WP3 Cap 6: Generalization A5] Running 10 seeds (workers={workers})...", flush=True)
    conds = ["UAN_ThreeFactor_STDP_A5", "UAN_Full_Compartmental_A5", "ParamMatched_Linear_8p", "Conv_MLP_130p", "Conv_GRU_230p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s, r in ex.map(_cap6_a5_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
            u = r["UAN_ThreeFactor_STDP_A5"]
            k = r["UAN_Full_Compartmental_A5"]
            print(f"  [Cap 6 A5] seed {s}: STDP_A5 ID={u['id_acc']:.2f}/OOD={u['mean_ood_acc']:.2f}, Full_A5 ID={k['id_acc']:.2f}/OOD={k['mean_ood_acc']:.2f}", flush=True)

    summary = {}
    for c in conds:
        ps = per_seed[c]
        ex0 = ps["101"]
        summary[c] = {
            "trainable_params": ex0["trainable_params"],
            "total_params": ex0["total_params"],
            "directed_edges": ex0["directed_edges"],
            "id_acc": summarize([ps[str(s)]["id_acc"] for s in SEEDS_10]),
            "mean_ood_acc": summarize([ps[str(s)]["mean_ood_acc"] for s in SEEDS_10]),
            "degradation_gap": summarize([ps[str(s)]["degradation_gap"] for s in SEEDS_10]),
            "ood_jitter_4ms": summarize([ps[str(s)]["ood_by_regime"]["jitter_4ms"] for s in SEEDS_10]),
            "ood_dropout_30pct": summarize([ps[str(s)]["ood_by_regime"]["dropout_30pct"] for s in SEEDS_10]),
            "ood_rate_scale_1_5x": summarize([ps[str(s)]["ood_by_regime"]["rate_scale_1_5x"] for s in SEEDS_10]),
            "seeds_ood_ge_080": int(sum(1 for s in SEEDS_10 if ps[str(s)]["mean_ood_acc"] >= 0.80)),
            "total_wall_s_10seeds": float(sum(ps[str(s)]["wall_s"] for s in SEEDS_10)),
            "device": ex0["device"],
            "per_seed": ps,
        }
    best_uan = max(
        ["UAN_ThreeFactor_STDP_A5", "UAN_Full_Compartmental_A5"],
        key=lambda k: summary[k]["mean_ood_acc"]["mean"],
    )
    pm_gap = summary["ParamMatched_Linear_8p"]["degradation_gap"]["mean"]
    u_ood = summary[best_uan]["mean_ood_acc"]["mean"]
    u_gap = summary[best_uan]["degradation_gap"]["mean"]
    passed = bool(u_ood >= 0.80 and u_gap <= pm_gap)
    decision = "Retain" if passed else ("Refine" if u_ood >= 0.70 else "Reject")
    print(f"  [Cap 6 A5] best={best_uan} ID={summary[best_uan]['id_acc']['mean']:.3f} OOD={u_ood:.3f} gap={u_gap:.3f} (PM gap={pm_gap:.3f}) -> {decision}", flush=True)
    return {
        "capability": "6_generalization_A5",
        "preregistered_threshold": "OOD accuracy >= 0.80 AND degradation <= parameter-matched baseline",
        "best_uan_variant": best_uan,
        "passed": passed,
        "decision": decision,
        "split": {"train_clean": 80, "val_clean": 40, "test_id": 60, "test_ood_each": 60, "seeds": SEEDS_10},
        "conditions": summary,
    }


# ---------------------------------------------------------------------------
# Cap 7: Stability / Continual Learning
# ---------------------------------------------------------------------------
def _cap7_a5_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    t1_tr = _gen_stab_trials(np.random.default_rng(seed + 7100), 60, "t1")
    t1_te = _gen_stab_trials(np.random.default_rng(seed + 7200), 40, "t1")
    regimes = {
        "partial_conflict": (
            _gen_stab_trials(np.random.default_rng(seed + 7300), 60, "partial_t2"),
            _gen_stab_trials(np.random.default_rng(seed + 7400), 40, "partial_t2"),
        ),
        "full_reversal": (
            _gen_stab_trials(np.random.default_rng(seed + 7500), 60, "full_t2"),
            _gen_stab_trials(np.random.default_rng(seed + 7600), 40, "full_t2"),
        ),
    }

    out: Dict[str, Any] = {}
    for rname, (t2_tr, t2_te) in regimes.items():
        rdict: Dict[str, Any] = {}
        for cond, base_cond, homeo in [
            ("UAN_Fixed", "UAN_Fixed", False),
            ("UAN_ThreeFactor_STDP_A5", "UAN_ThreeFactor_STDP", False),
            ("UAN_ThreeFactor_STDP_A5_Homeostatic", "UAN_ThreeFactor_STDP_Homeostatic", True),
        ]:
            t0 = time.perf_counter()
            clf = UANMicrocircuitClassifier(
                n_in=4, condition=base_cond, seed=seed, dt_ms=0.5,
                sequence_mode=False, eta=0.22, tau_e_ms=120.0, homeostasis=homeo,
            )
            if clf.use_stdp:
                for sp, y in t1_tr:
                    _run_a5_trial(clf, sp, target_y=y, learn=True, apply_homeo=homeo)
            acc_t1_b = sum(1 for sp, y in t1_te if _run_a5_trial(clf, sp, None, False) == y) / len(t1_te)
            if clf.use_stdp:
                for sp, y in t2_tr:
                    _run_a5_trial(clf, sp, target_y=y, learn=True, apply_homeo=homeo)
            acc_t2 = sum(1 for sp, y in t2_te if _run_a5_trial(clf, sp, None, False) == y) / len(t2_te)
            acc_t1_a = sum(1 for sp, y in t1_te if _run_a5_trial(clf, sp, None, False) == y) / len(t1_te)
            rdict[cond] = {
                "trainable_params": clf.trainable_params,
                "total_params": clf.total_params,
                "directed_edges": clf.directed_edges,
                "acc_t1_before": acc_t1_b,
                "acc_t2": acc_t2,
                "acc_t1_after": acc_t1_a,
                "forgetting": float(acc_t1_b - acc_t1_a),
                "joint_score": float(0.5 * (acc_t1_a + acc_t2)),
                "wall_s": time.perf_counter() - t0,
                "device": "cpu (1-thread float64)",
            }
        rdict["ParamMatched_Linear_8p"] = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "linear")
        rdict["Conv_MLP_130p"] = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "mlp")
        rdict["Conv_GRU_230p"] = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "gru")
        out[rname] = rdict
    return seed, out


def run_cap7_a5(workers: int) -> Dict[str, Any]:
    print(f"[WP3 Cap 7: Stability A5] Running 10 seeds x 2 regimes (workers={workers})...", flush=True)
    conds = [
        "UAN_Fixed",
        "UAN_ThreeFactor_STDP_A5",
        "UAN_ThreeFactor_STDP_A5_Homeostatic",
        "ParamMatched_Linear_8p",
        "Conv_MLP_130p",
        "Conv_GRU_230p",
    ]
    per_reg: Dict[str, Dict[str, Dict[str, Any]]] = {
        "partial_conflict": {c: {} for c in conds},
        "full_reversal": {c: {} for c in conds},
    }
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s, r in ex.map(_cap7_a5_one_seed, SEEDS_10):
            for reg in ("partial_conflict", "full_reversal"):
                for c in conds:
                    per_reg[reg][c][str(s)] = r[reg][c]
            pc = r["partial_conflict"]["UAN_ThreeFactor_STDP_A5"]
            fr = r["full_reversal"]["UAN_ThreeFactor_STDP_A5"]
            print(
                f"  [Cap 7 A5] seed {s}: partial T1b={pc['acc_t1_before']:.2f} T2={pc['acc_t2']:.2f} T1a={pc['acc_t1_after']:.2f} | "
                f"full T1b={fr['acc_t1_before']:.2f} T2={fr['acc_t2']:.2f} T1a={fr['acc_t1_after']:.2f}",
                flush=True,
            )

    reg_summary = {}
    for reg in ("partial_conflict", "full_reversal"):
        csum = {}
        for c in conds:
            ps = per_reg[reg][c]
            ex0 = ps["101"]
            csum[c] = {
                "trainable_params": ex0["trainable_params"],
                "total_params": ex0["total_params"],
                "directed_edges": ex0["directed_edges"],
                "acc_t1_before": summarize([ps[str(s)]["acc_t1_before"] for s in SEEDS_10]),
                "acc_t2": summarize([ps[str(s)]["acc_t2"] for s in SEEDS_10]),
                "acc_t1_after": summarize([ps[str(s)]["acc_t1_after"] for s in SEEDS_10]),
                "forgetting": summarize([ps[str(s)]["forgetting"] for s in SEEDS_10]),
                "joint_score": summarize([ps[str(s)]["joint_score"] for s in SEEDS_10]),
                "seeds_t2_ge_070": int(sum(1 for s in SEEDS_10 if ps[str(s)]["acc_t2"] >= 0.70)),
                "total_wall_s_10seeds": float(sum(ps[str(s)]["wall_s"] for s in SEEDS_10)),
                "device": ex0["device"],
                "per_seed": ps,
            }
        u = csum["UAN_ThreeFactor_STDP_A5"]
        pm = csum["ParamMatched_Linear_8p"]
        t2_ok = bool(u["acc_t2"]["mean"] >= 0.70)
        joint_ok = bool(u["joint_score"]["mean"] > pm["joint_score"]["mean"])
        reg_summary[reg] = {
            "passed_regime": bool(t2_ok and joint_ok),
            "uan_acc_t2_ge_070": t2_ok,
            "uan_joint_gt_param_matched": joint_ok,
            "forgetting_interpretable": t2_ok,
            "conditions": csum,
        }

    passed = bool(reg_summary["partial_conflict"]["passed_regime"] and reg_summary["full_reversal"]["passed_regime"])
    any_t2 = bool(reg_summary["partial_conflict"]["uan_acc_t2_ge_070"] or reg_summary["full_reversal"]["uan_acc_t2_ge_070"])
    decision = "Retain" if passed else ("Refine" if any_t2 else "Reject")
    print(f"  [Cap 7 A5] partial pass={reg_summary['partial_conflict']['passed_regime']}, full pass={reg_summary['full_reversal']['passed_regime']} -> {decision}", flush=True)
    return {
        "capability": "7_stability_A5",
        "preregistered_threshold": "Acc_T2 >= 0.70 (no rigidity deadlock) AND joint score > parameter-matched baseline",
        "forgetting_definition": "Forgetting = Acc_T1_before - Acc_T1_after (NEVER interpreted as stability unless Acc_T2 >= 0.70)",
        "passed": passed,
        "decision": decision,
        "split": {"task1_train": 60, "task2_train": 60, "task1_test": 40, "task2_test": 40, "seeds": SEEDS_10},
        "regimes": reg_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    t0 = time.perf_counter()

    c5 = run_cap5_a5(args.workers)
    c6 = run_cap6_a5(args.workers)
    c7 = run_cap7_a5(args.workers)

    out = {
        "work_package": "v0.7.2_WP3_cap5_cap6_cap7_retest_A5",
        "protocol_file": "docs/validation/V0_7_2_VALIDATION_PROTOCOL.md",
        "protocol_sha256": hashlib.sha256((REPO_ROOT / "docs" / "validation" / "V0_7_2_VALIDATION_PROTOCOL.md").read_bytes()).hexdigest(),
        "precision_mode": "cpu_float64_verified_reference",
        "cap5": c5,
        "cap6": c6,
        "cap7": c7,
        "total_wall_s": time.perf_counter() - t0,
    }
    out_path = REPO_ROOT / "docs" / "validation" / "V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"WROTE {out_path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
