"""DRAFT — NOT ADOPTED: Proposed Phase 5C Confirmation Gate Evaluator (Seeds 901-910).

STATUS: DRAFT — NOT ADOPTED.
No thresholds, budgets, or gates in this file are adopted until Damian Arthur Palumbo
explicitly approves them. Do not run this evaluator on locked confirmation seeds 901-910
until the confirmation protocol is approved and frozen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROPOSED_CONFIRMATION_SEEDS: Tuple[int, ...] = tuple(range(901, 911))
BOOTSTRAP_RESAMPLES: int = 10_000
BOOTSTRAP_SEED: int = 20261229

# DRAFT — NOT ADOPTED proposed gate thresholds (pending Damian's approval)
DRAFT_PROPOSED_THRESHOLDS: Dict[str, Any] = {
    "status": "DRAFT_NOT_ADOPTED",
    "G5C_1_retention_preservation": {
        "p2_joint_min": 0.930,
        "p2_forgetting_max": 0.030,
        "p2_neg_transfer_max_seeds": 3,
    },
    "G5C_2_ladder_forward_transfer": {
        "p2_very_limited_delta_aulc_min": 0.020,
        "p2_very_limited_pos_seeds_min": 7,
        "p2_limited_delta_aulc_min": 0.015,
        "p2_limited_pos_seeds_min": 7,
    },
    "G5C_3_routing_consolidation_stability": {
        "l1_shift_reduction_min_fraction": 0.35,  # vs continuously adaptive C
        "cosine_stability_min": 0.970,
        "top1_preservation_min": 0.75,
        "effective_branches_min": 2.50,
        "joint_drop_vs_adaptive_max": 0.015,
    },
    "G5C_4_context_gating_no_oracle_degradation": {
        "inferred_vs_oracle_acc_gap_max": 0.030,
        "context_id_acc_min": 0.900,
    },
    "G5C_5_numerical_and_hygiene": {
        "max_nan_inf": 0,
        "max_cpu_vs_cuda_f64_diff": 1e-9,
        "default_path_max_diff": 0.0,
    },
}


def paired_bootstrap_ci(vals: List[float], n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def _mname(r: Dict[str, Any]) -> str:
    return r["baseline_name"] if "baseline_name" in r else r["config"]["name"]


def evaluate_draft(records: List[Dict[str, Any]], primary_candidate: str, adaptive_ref: str = "C_U4_LearnedRouting") -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": "DRAFT_NOT_ADOPTED",
        "primary_candidate": primary_candidate,
        "adaptive_ref": adaptive_ref,
        "proposed_thresholds": DRAFT_PROPOSED_THRESHOLDS,
        "pairs": {},
    }
    for pair in ("P2_Cap7_PartialConflict_Reuse", "P3_TemporalSequence_OrderTransfer"):
        rs = [r for r in records if r["pair_id"] == pair and _mname(r) == primary_candidate]
        rs_c = [r for r in records if r["pair_id"] == pair and _mname(r) == adaptive_ref]
        if not rs:
            continue
        p_summary: Dict[str, Any] = {
            "n_seeds": len(rs),
            "acc_a_before": float(np.mean([r["acc_a_before"] for r in rs])),
            "acc_a_after": float(np.mean([r["acc_a_after"] for r in rs])),
            "acc_b_ab": float(np.mean([r["acc_b_ab"] for r in rs])),
            "acc_b_scratch": float(np.mean([r["acc_b_scratch"] for r in rs])),
            "acc_b_frozen_shared": float(np.mean([r["acc_b_frozen_shared"] for r in rs])),
            "joint": float(np.mean([r["joint"] for r in rs])),
            "forgetting": float(np.mean([r["forgetting"] for r in rs])),
            "neg_transfer_seeds": int(sum(1 for r in rs if r["negative_transfer"])),
            "ladder": {},
        }
        for tier in ("very_limited", "limited", "moderate", "full"):
            vals = [r["ladder"][tier]["delta_aulc"] for r in rs if "ladder" in r]
            if vals:
                m, lo, hi = paired_bootstrap_ci(vals)
                p_summary["ladder"][tier] = {
                    "mean_delta_aulc": m,
                    "ci95": [lo, hi],
                    "pos_seeds": int(sum(1 for v in vals if v > 0.0)),
                    "mean_joint": float(np.mean([r["ladder"][tier]["joint"] for r in rs])),
                }
        if "routing_metrics" in rs[0]:
            l1_cand = float(np.mean([r["routing_metrics"]["l1_shift_a_to_b"] for r in rs]))
            l1_c = float(np.mean([r["routing_metrics"]["l1_shift_a_to_b"] for r in rs_c])) if rs_c else 0.0
            p_summary["routing"] = {
                "entropy_after_b": float(np.mean([r["routing_metrics"]["entropy_after_b"] for r in rs])),
                "effective_branches_after_b": float(np.mean([r["routing_metrics"]["effective_branches_after_b"] for r in rs])),
                "l1_shift_a_to_b": l1_cand,
                "l1_shift_reduction_vs_adaptive": float((l1_c - l1_cand) / l1_c) if l1_c > 1e-12 else 0.0,
                "cosine_stability_a_to_b": float(np.mean([r["routing_metrics"]["cosine_stability_a_to_b"] for r in rs])),
                "top1_preservation_a_to_b": float(np.mean([r["routing_metrics"]["top1_preservation_a_to_b"] for r in rs])),
            }
        out["pairs"][pair] = p_summary
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="DRAFT — NOT ADOPTED Phase 5C confirmation evaluator")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--candidate", type=str, default="E_U4_STCConsolidatedRouting")
    args = ap.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    recs = list(data["records"].values()) if isinstance(data["records"], dict) else data["records"]
    res = evaluate_draft(recs, primary_candidate=args.candidate)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

