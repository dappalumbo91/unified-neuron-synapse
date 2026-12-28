"""v0.7.1 Work Package 2: STDP Silent-Output Deadlock Diagnosis & Independent Ablations.

Strictly follows docs/validation/V0_7_1_REMEDIATION_PROTOCOL.md without modifying
any v0.7.0 artifact.
"""
from __future__ import annotations

from dataclasses import replace
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_v070_caps_3_5_6_7 import (
    SEEDS_10,
    UANMicrocircuitClassifier,
    _gen_seq_trials,
    _run_gru_baseline,
    _run_linear_baseline,
    _seq_features_4,
    summarize,
)


def _bag_of_events_features_2(trials: List[Tuple[np.ndarray, int]]) -> Tuple[np.ndarray, np.ndarray]:
    xs = [sp.sum(axis=0) for sp, _ in trials]
    ys = [y for _, y in trials]
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def run_trial_instrumented(
    clf: UANMicrocircuitClassifier,
    spike_train: np.ndarray,
    target_y: int | None = None,
    learn: bool = False,
    ablation: str = "A0_v070_Baseline",
) -> Dict[str, Any]:
    """Run one trial with full 4-level instrumentation and optional predeclared ablation."""
    clf.reset_trial_state()
    T = spike_train.shape[0]
    out_counts = [0, 0]
    out_v_max = [-1e9, -1e9]
    p_peak_per_edge = [0.0] * len(clf.edge_post_out)
    r_max = 0.0

    for t in range(T):
        i_ext_map = {}
        for ch in range(clf.n_in):
            if spike_train[t, ch] > 0.5:
                cur = torch.zeros((1, 1), dtype=torch.float64)
                cur[0, 0] = 2500.0
                i_ext_map[ch] = cur
        outs = clf.net.step(i_ext_by_neuron=i_ext_map, modulator_delta=0.0, dt_ms=clf.dt_ms)
        for oi in (0, 1):
            o = outs[clf.n_in + oi]
            if bool(o.spikes[0].item()):
                out_counts[oi] += 1
            v_soma = float(o.v_mV[0, clf.net.neurons[clf.n_in + oi].soma_idx].item())
            if v_soma > out_v_max[oi]:
                out_v_max[oi] = v_soma
        for ei, pl in enumerate(clf.net.plasticity):
            if pl is not None:
                pv = float(pl.p.max().item())
                if pv > p_peak_per_edge[ei]:
                    p_peak_per_edge[ei] = pv
                rv = float(pl.r.max().item())
                if rv > r_max:
                    r_max = rv

    if out_counts[0] != out_counts[1]:
        pred = 0 if out_counts[0] > out_counts[1] else 1
    else:
        pred = 0 if out_v_max[0] >= out_v_max[1] else 1

    e_vals = [float(pl.e.item()) if pl is not None else 0.0 for pl in clf.net.plasticity]
    max_abs_dw = 0.0

    if learn and target_y is not None and clf.use_stdp:
        use_bounded = ablation in ("A1_BoundedStep", "A5_Combined_A1_A3")
        use_soft = (ablation == "A2_SoftBound")
        use_sub = ablation in ("A3_SubthresholdEligibility", "A5_Combined_A1_A3")
        use_homeo = (ablation == "A4_HomeostasisOnly")

        for ei, out_idx in enumerate(clf.edge_post_out):
            plast = clf.net.plasticity[ei]
            if plast is None:
                continue
            if out_idx == target_y:
                delta = 1.0 if pred != target_y else 0.25
            else:
                delta = -1.0 if (out_counts[out_idx] > 0 or pred != target_y) else -0.15

            w_old = float(clf.net.synapses[ei].w.item())
            e_eff = float(plast.e.item())

            if use_sub and out_counts[out_idx] == 0 and delta > 0.0:
                v_rest = -70.0
                v_th = float(clf.net.neurons[clf.n_in + out_idx].cfg.v_thresh_ais_mV)
                dep_frac = max(0.0, min(1.0, (out_v_max[out_idx] - v_rest) / max(1.0, (v_th - v_rest))))
                e_eff = 0.5 * p_peak_per_edge[ei] * dep_frac

            if use_bounded:
                e_eff = max(-2.0, min(2.0, e_eff))

            eta_eff = 0.04 if use_bounded else float(plast.cfg.eta)
            raw_step = eta_eff * delta * e_eff

            if use_soft:
                if raw_step >= 0.0:
                    dw = raw_step * (plast.cfg.w_max - w_old)
                else:
                    dw = raw_step * (w_old - plast.cfg.w_min)
            else:
                dw = raw_step

            w_new = max(plast.cfg.w_min, min(plast.cfg.w_max, w_old + dw))
            max_abs_dw = max(max_abs_dw, abs(w_new - w_old))
            clf.net.synapses[ei].set_weights(torch.tensor([w_new], dtype=torch.float64))

        if use_homeo:
            for oi in (0, 1):
                if out_counts[oi] == 0:
                    clf.v_thresh_curr[oi] = max(-54.0, clf.v_thresh_curr[oi] - 0.8)
                elif out_counts[oi] > 3:
                    clf.v_thresh_curr[oi] = min(-40.0, clf.v_thresh_curr[oi] + 0.3)
                clf.net.neurons[clf.n_in + oi].cfg = replace(
                    clf.net.neurons[clf.n_in + oi].cfg, v_thresh_ais_mV=clf.v_thresh_curr[oi]
                )

    return {
        "pred": pred,
        "out_counts": out_counts,
        "out_v_max": out_v_max,
        "p_max": max(p_peak_per_edge) if p_peak_per_edge else 0.0,
        "r_max": r_max,
        "e_vals": e_vals,
        "max_abs_dw": max_abs_dw,
    }


def _wp2_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    tr = _gen_seq_trials(np.random.default_rng(seed + 3100), 80, shifted=False)
    va = _gen_seq_trials(np.random.default_rng(seed + 3200), 40, shifted=False)
    # Disjoint fresh held-out RNG streams per V0_7_1_REMEDIATION_PROTOCOL.md
    te_fresh_id = _gen_seq_trials(np.random.default_rng(seed + 10300), 80, shifted=False)
    te_fresh_ood = _gen_seq_trials(np.random.default_rng(seed + 10400), 80, shifted=True)

    ablations = [
        "A0_v070_Baseline",
        "A1_BoundedStep",
        "A2_SoftBound",
        "A3_SubthresholdEligibility",
        "A4_HomeostasisOnly",
        "A5_Combined_A1_A3",
    ]
    res: Dict[str, Any] = {"ablations": {}, "diagnosis_A0": {}, "task_validity": {}}

    for ab in ablations:
        t0 = time.perf_counter()
        clf = UANMicrocircuitClassifier(
            n_in=2,
            condition="UAN_ThreeFactor_STDP_Homeostatic" if ab == "A4_HomeostasisOnly" else "UAN_ThreeFactor_STDP",
            seed=seed,
            dt_ms=0.5,
            sequence_mode=True,
            eta=0.22,
            tau_e_ms=120.0,
            homeostasis=(ab == "A4_HomeostasisOnly"),
        )
        zero_out0 = 0
        zero_out1 = 0
        zero_both = 0
        zero_e_out0 = 0
        zero_e_out1 = 0
        first_dead_any = None
        p_maxs, r_maxs, dws = [], [], []
        pinned_after_t0 = 0

        for ti, (sp, y) in enumerate(tr):
            info = run_trial_instrumented(clf, sp, target_y=y, learn=True, ablation=ab)
            c0, c1 = info["out_counts"]
            if c0 == 0:
                zero_out0 += 1
            if c1 == 0:
                zero_out1 += 1
            if c0 == 0 and c1 == 0:
                zero_both += 1
            if (c0 == 0 or c1 == 0) and first_dead_any is None:
                first_dead_any = ti
            e0_abs = max(abs(info["e_vals"][ei]) for ei, oi in enumerate(clf.edge_post_out) if oi == 0)
            e1_abs = max(abs(info["e_vals"][ei]) for ei, oi in enumerate(clf.edge_post_out) if oi == 1)
            if e0_abs < 1e-12:
                zero_e_out0 += 1
            if e1_abs < 1e-12:
                zero_e_out1 += 1
            p_maxs.append(info["p_max"])
            r_maxs.append(info["r_max"])
            dws.append(info["max_abs_dw"])
            if ti == 0:
                pinned_after_t0 = sum(1 for s in clf.net.synapses if float(s.w.item()) <= 0.051)

        val_acc = sum(1 for sp, y in va if run_trial_instrumented(clf, sp, learn=False, ablation=ab)["pred"] == y) / len(va)
        id_acc = sum(1 for sp, y in te_fresh_id if run_trial_instrumented(clf, sp, learn=False, ablation=ab)["pred"] == y) / len(te_fresh_id)
        ood_acc = sum(1 for sp, y in te_fresh_ood if run_trial_instrumented(clf, sp, learn=False, ablation=ab)["pred"] == y) / len(te_fresh_ood)

        final_w = [round(float(s.w.item()), 4) for s in clf.net.synapses]
        res["ablations"][ab] = {
            "trainable_params": clf.trainable_params,
            "total_params": clf.total_params,
            "directed_edges": clf.directed_edges,
            "val_acc": val_acc,
            "fresh_id_acc": id_acc,
            "fresh_ood_acc": ood_acc,
            "zero_spike_trials_out0": zero_out0,
            "zero_spike_trials_out1": zero_out1,
            "zero_spike_trials_both": zero_both,
            "zero_e_trials_out0": zero_e_out0,
            "zero_e_trials_out1": zero_e_out1,
            "max_single_trial_abs_dw": float(max(dws)),
            "pinned_at_w_min_after_t0": pinned_after_t0,
            "final_weights": final_w,
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (1-thread float64)",
        }
        if ab == "A0_v070_Baseline":
            res["diagnosis_A0"] = {
                "p_max_mean": float(np.mean(p_maxs)),
                "r_max_mean": float(np.mean(r_maxs)),
                "zero_spike_trials_out0": zero_out0,
                "zero_spike_trials_out1": zero_out1,
                "zero_spike_trials_both": zero_both,
                "first_dead_trial_any_output": first_dead_any,
                "zero_e_trials_out0": zero_e_out0,
                "zero_e_trials_out1": zero_e_out1,
                "max_single_trial_abs_dw": float(max(dws)),
                "pinned_at_w_min_after_t0": pinned_after_t0,
                "final_weights": final_w,
            }

    # Task validity comparators on fresh held-out streams
    lin_seq = _run_linear_baseline(tr, te_fresh_id, seed, _seq_features_4, extra_sets={"fresh_ood_acc": te_fresh_ood})
    lin_seq["fresh_id_acc"] = lin_seq["test_acc"]
    lin_seq["fresh_ood_acc"] = lin_seq["extra_evals"]["fresh_ood_acc"]

    lin_boe = _run_linear_baseline(tr, te_fresh_id, seed, _bag_of_events_features_2, extra_sets={"fresh_ood_acc": te_fresh_ood})
    lin_boe["fresh_id_acc"] = lin_boe["test_acc"]
    lin_boe["fresh_ood_acc"] = lin_boe["extra_evals"]["fresh_ood_acc"]

    gru = _run_gru_baseline(tr, te_fresh_id, seed, hidden=6, extra_sets={"fresh_ood_acc": te_fresh_ood})
    gru["fresh_id_acc"] = gru["test_acc"]
    gru["fresh_ood_acc"] = gru["extra_evals"]["fresh_ood_acc"]

    res["task_validity"] = {
        "ParamMatched_Linear_8p_TwoHalfBins": lin_seq,
        "BagOfEvents_Linear_4p_OrderBlind": lin_boe,
        "Conv_GRU_194p_CausalStreaming": gru,
    }
    return seed, res


def run_wp2() -> Dict[str, Any]:
    print("[WP2: STDP Remediation] Running 10-seed diagnosis & 6 independent ablations...", flush=True)
    ablations = [
        "A0_v070_Baseline",
        "A1_BoundedStep",
        "A2_SoftBound",
        "A3_SubthresholdEligibility",
        "A4_HomeostasisOnly",
        "A5_Combined_A1_A3",
    ]
    tv_names = [
        "ParamMatched_Linear_8p_TwoHalfBins",
        "BagOfEvents_Linear_4p_OrderBlind",
        "Conv_GRU_194p_CausalStreaming",
    ]
    per_seed_ab: Dict[str, Dict[str, Any]] = {a: {} for a in ablations}
    per_seed_diag: Dict[str, Any] = {}
    per_seed_tv: Dict[str, Dict[str, Any]] = {k: {} for k in tv_names}

    with ProcessPoolExecutor(max_workers=5) as ex:
        for s, r in ex.map(_wp2_one_seed, SEEDS_10):
            per_seed_diag[str(s)] = r["diagnosis_A0"]
            for a in ablations:
                per_seed_ab[a][str(s)] = r["ablations"][a]
            for k in tv_names:
                per_seed_tv[k][str(s)] = r["task_validity"][k]
            print(
                f"  [WP2] seed {s}: A0={r['ablations']['A0_v070_Baseline']['fresh_id_acc']:.2f} "
                f"A1={r['ablations']['A1_BoundedStep']['fresh_id_acc']:.2f} "
                f"A2={r['ablations']['A2_SoftBound']['fresh_id_acc']:.2f} "
                f"A3={r['ablations']['A3_SubthresholdEligibility']['fresh_id_acc']:.2f} "
                f"A4={r['ablations']['A4_HomeostasisOnly']['fresh_id_acc']:.2f} "
                f"A5={r['ablations']['A5_Combined_A1_A3']['fresh_id_acc']:.2f}",
                flush=True,
            )

    ab_summary: Dict[str, Any] = {}
    for a in ablations:
        ids = [per_seed_ab[a][str(s)]["fresh_id_acc"] for s in SEEDS_10]
        oods = [per_seed_ab[a][str(s)]["fresh_ood_acc"] for s in SEEDS_10]
        n_id_gt75 = int(sum(1 for x in ids if x > 0.75))
        n_ood_gt75 = int(sum(1 for x in oods if x > 0.75))
        passed = (
            float(np.mean(ids)) >= 0.85
            and float(np.mean(oods)) >= 0.85
            and n_id_gt75 >= 8
            and n_ood_gt75 >= 8
        )
        ab_summary[a] = {
            "trainable_params": per_seed_ab[a]["101"]["trainable_params"],
            "total_params": per_seed_ab[a]["101"]["total_params"],
            "directed_edges": per_seed_ab[a]["101"]["directed_edges"],
            "fresh_id_acc": summarize(ids),
            "fresh_ood_acc": summarize(oods),
            "seeds_gt_075_id": n_id_gt75,
            "seeds_gt_075_ood": n_ood_gt75,
            "passed_gate": passed,
            "mean_zero_spike_trials_min_out": float(
                np.mean([max(per_seed_ab[a][str(s)]["zero_spike_trials_out0"], per_seed_ab[a][str(s)]["zero_spike_trials_out1"]) for s in SEEDS_10])
            ),
            "mean_max_abs_dw": float(np.mean([per_seed_ab[a][str(s)]["max_single_trial_abs_dw"] for s in SEEDS_10])),
            "total_wall_s_10seeds": float(sum(per_seed_ab[a][str(s)]["wall_s"] for s in SEEDS_10)),
            "per_seed": per_seed_ab[a],
        }
        print(
            f"  [WP2 SUMMARY] {a:28s}: ID={ab_summary[a]['fresh_id_acc']['mean']:.3f}±{ab_summary[a]['fresh_id_acc']['sd']:.3f} "
            f"({n_id_gt75}/10>0.75), OOD={ab_summary[a]['fresh_ood_acc']['mean']:.3f}±{ab_summary[a]['fresh_ood_acc']['sd']:.3f} "
            f"({n_ood_gt75}/10>0.75) -> {'PASS' if passed else 'FAIL'}",
            flush=True,
        )

    tv_summary: Dict[str, Any] = {}
    for k in tv_names:
        ids = [per_seed_tv[k][str(s)]["fresh_id_acc"] for s in SEEDS_10]
        oods = [per_seed_tv[k][str(s)]["fresh_ood_acc"] for s in SEEDS_10]
        tv_summary[k] = {
            "total_params": per_seed_tv[k]["101"]["total_params"],
            "fresh_id_acc": summarize(ids),
            "fresh_ood_acc": summarize(oods),
            "per_seed": per_seed_tv[k],
        }

    diag_summary = {
        "p_max_mean_across_seeds": float(np.mean([per_seed_diag[str(s)]["p_max_mean"] for s in SEEDS_10])),
        "r_max_mean_across_seeds": float(np.mean([per_seed_diag[str(s)]["r_max_mean"] for s in SEEDS_10])),
        "mean_max_single_trial_abs_dw": float(np.mean([per_seed_diag[str(s)]["max_single_trial_abs_dw"] for s in SEEDS_10])),
        "mean_weights_pinned_at_w_min_after_t0": float(np.mean([per_seed_diag[str(s)]["pinned_at_w_min_after_t0"] for s in SEEDS_10])),
        "seeds_with_dead_output_neuron_ge_50_trials": int(
            sum(1 for s in SEEDS_10 if max(per_seed_diag[str(s)]["zero_spike_trials_out0"], per_seed_diag[str(s)]["zero_spike_trials_out1"]) >= 50)
        ),
        "per_seed": per_seed_diag,
    }

    best_ab = max(ablations, key=lambda k: ab_summary[k]["fresh_ood_acc"]["mean"])
    return {
        "work_package": "WP2_stdp_remediation",
        "protocol_version": "v0.7.1",
        "preregistered_gate": "Mean fresh-ID and fresh-OOD >= 0.85 AND >= 8/10 seeds > 0.75 on both",
        "best_ablation": best_ab,
        "best_passed": ab_summary[best_ab]["passed_gate"],
        "four_level_diagnosis_v070_A0": diag_summary,
        "ablations": ab_summary,
        "task_validity_comparators": tv_summary,
    }


if __name__ == "__main__":
    out_path = REPO_ROOT / "docs" / "validation" / "V0_7_1_WP2_STDP_REMEDIATION.json"
    result = run_wp2()
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"WP2_DONE -> {out_path}", flush=True)
