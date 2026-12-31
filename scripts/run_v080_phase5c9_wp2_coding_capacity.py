"""Phase 5C.9 WP2: Output Coding Capacity Analysis.

Measures what the frozen network output can express across four coding families
(plus sub-feature ablations of the existing readout vector) without adding any
new coding mechanisms:
  1. count_only (2-D total output spike counts)
  2. timing_only (9-D spike latencies + early/late fraction, strictly excluding total count)
  3. count_plus_timing (13-D full spike count + windowed counts + spike-time sequence)
  4. population_readout_features (24-D existing network readout_feat)
     - readout_spikes_subcode (6-D count + early/late counts from readout_feat)
     - readout_subthreshold_subcode (18-D soma + early/late dendritic voltages from readout_feat)
     - readout_dend_temporal_subcode (16-D early/late dendritic voltages from readout_feat)

All decoders are fitted strictly on Task B train split (60 trials) and evaluated on
held-out Task B test split (40 trials) with zero test leakage.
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

OUT_WP2 = Path("docs/validation/V0_8_0_PHASE5C9_WP2_CODING_CAPACITY.json")

CODE_FAMILIES = [
    "count_only",
    "timing_only",
    "count_plus_timing",
    "population_readout_features",
    "readout_spikes_subcode",
    "readout_subthreshold_subcode",
    "readout_dend_temporal_subcode",
]


def extract_code_arrays(d: Any) -> Dict[str, tuple[np.ndarray, np.ndarray]]:
    s8a_tr = d["b_tr_stage8a_readout_features"]
    s8a_te = d["b_te_stage8a_readout_features"]
    spike_idx = [0, 1, 20, 21, 22, 23]
    return {
        "count_only": (d["b_tr_stage6_output_spike_count"], d["b_te_stage6_output_spike_count"]),
        "timing_only": (d["b_tr_stage7_timing_only"], d["b_te_stage7_timing_only"]),
        "count_plus_timing": (d["b_tr_stage7_output_spike_timing"], d["b_te_stage7_output_spike_timing"]),
        "population_readout_features": (s8a_tr, s8a_te),
        "readout_spikes_subcode": (s8a_tr[:, :, spike_idx], s8a_te[:, :, spike_idx]),
        "readout_subthreshold_subcode": (s8a_tr[:, :, 2:20], s8a_te[:, :, 2:20]),
        "readout_dend_temporal_subcode": (s8a_tr[:, :, 4:20], s8a_te[:, :, 4:20]),
    }


def analyze_condition_wp2(cohort: str, cname: str) -> Dict[str, Any]:
    cache_path = CACHE_DIR / f"{cohort}_{cname}.npz"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing WP1 cache: {cache_path}")
    d = np.load(cache_path)
    seeds = [int(s) for s in d["seeds"].tolist()]
    y_tr = d["b_tr_y"]
    y_te = d["b_te_y"]
    codes = extract_code_arrays(d)

    summary: Dict[str, Any] = {}
    per_seed_lin: Dict[str, List[float]] = {}
    per_seed_rbf: Dict[str, List[float]] = {}
    for fname in CODE_FAMILIES:
        X_tr_all, X_te_all = codes[fname]
        lin_te, lin_tr, rbf_te = [], [], []
        for bi in range(len(seeds)):
            dec = fit_eval_decoders(X_tr_all[bi], y_tr[bi], X_te_all[bi], y_te[bi], lam=1.0)
            lin_te.append(dec["linear_test_acc"])
            lin_tr.append(dec["linear_train_acc"])
            rbf_te.append(dec["rbf_test_acc"])
        per_seed_lin[fname] = lin_te
        per_seed_rbf[fname] = rbf_te
        summary[fname] = {
            "dim": int(X_tr_all.shape[-1]),
            "linear_mean": round(float(np.mean(lin_te)), 4),
            "linear_ci95": ci95(lin_te),
            "linear_train_mean": round(float(np.mean(lin_tr)), 4),
            "rbf_mean": round(float(np.mean(rbf_te)), 4),
            "rbf_ci95": ci95(rbf_te),
            "per_seed_linear": [round(v, 4) for v in lin_te],
            "per_seed_rbf": [round(v, 4) for v in rbf_te],
        }

    # Paired coding-capacity comparisons
    n = len(seeds)
    timing_gain = [per_seed_lin["count_plus_timing"][i] - per_seed_lin["count_only"][i] for i in range(n)]
    timing_vs_cnt = [per_seed_lin["timing_only"][i] - per_seed_lin["count_only"][i] for i in range(n)]
    pop_vs_spk = [per_seed_lin["population_readout_features"][i] - per_seed_lin["count_plus_timing"][i] for i in range(n)]
    sub_vs_spk = [per_seed_lin["readout_subthreshold_subcode"][i] - per_seed_lin["readout_spikes_subcode"][i] for i in range(n)]

    return {
        "condition": cname,
        "cohort": cohort,
        "seeds": seeds,
        "codes": summary,
        "paired_deltas": {
            "count_plus_timing_minus_count_only": {
                "mean": round(float(np.mean(timing_gain)), 4),
                "ci95": ci95(timing_gain),
                "positive_seeds": int(sum(1 for v in timing_gain if v > 0.0)),
            },
            "timing_only_minus_count_only": {
                "mean": round(float(np.mean(timing_vs_cnt)), 4),
                "ci95": ci95(timing_vs_cnt),
                "positive_seeds": int(sum(1 for v in timing_vs_cnt if v > 0.0)),
            },
            "population_readout_minus_count_plus_timing": {
                "mean": round(float(np.mean(pop_vs_spk)), 4),
                "ci95": ci95(pop_vs_spk),
                "positive_seeds": int(sum(1 for v in pop_vs_spk if v > 0.0)),
            },
            "subthreshold_minus_spike_subcode": {
                "mean": round(float(np.mean(sub_vs_spk)), 4),
                "ci95": ci95(sub_vs_spk),
                "positive_seeds": int(sum(1 for v in sub_vs_spk if v > 0.0)),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=["primary", "replication"], choices=["primary", "replication"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "phase": "5C.9",
        "work_package": "WP2_output_coding_capacity",
        "baseline_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "decoder_protocol": "Train-only standardized linear Ridge (lam=1.0) and RBF-kernel Ridge (gamma=1/d, lam=1.0); no new coding mechanisms added.",
        "environment": {"python": platform.python_version()},
        "cohorts": {},
    }
    for cohort in args.cohorts:
        payload["cohorts"][cohort] = {}
        for cname in CONDITION_ORDER:
            rec = analyze_condition_wp2(cohort, cname)
            payload["cohorts"][cohort][cname] = rec
            c = rec["codes"]
            print(
                f"WP2 {cohort:11s}/{cname:32s} | "
                f"cnt={c['count_only']['linear_mean']:.3f} "
                f"tim={c['timing_only']['linear_mean']:.3f} "
                f"cnt+tim={c['count_plus_timing']['linear_mean']:.3f} "
                f"pop_ro={c['population_readout_features']['linear_mean']:.3f} "
                f"(sub={c['readout_subthreshold_subcode']['linear_mean']:.3f}, spk={c['readout_spikes_subcode']['linear_mean']:.3f})",
                flush=True,
            )
    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    save_json(OUT_WP2, payload)
    print(f"Saved {OUT_WP2} in {payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
