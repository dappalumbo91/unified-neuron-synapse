"""Evaluate v0.8.0 Phase 5 Confirmation Gates (G1..G5) exactly as frozen in V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


RESULTS_PATH = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_RESULTS.json")
CPU_REF_PATH = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_CPU_REF.json")
MANIFEST_PATH = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_MANIFEST.json")
EVAL_OUT = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_GATE_EVAL.json")
SEEDS = list(range(701, 711))
PAIRS = [
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
]


def paired_bootstrap_95ci(vals: List[float], n_resamples: int = 10000, rng_seed: int = 20261229) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_pos": int(np.sum(arr > 0.0)),
        "n_zero": int(np.sum(arr == 0.0)),
        "n_neg": int(np.sum(arr < 0.0)),
        "per_seed": [float(x) for x in arr],
    }


def _get_recs(records: Dict[str, Any], pair_id: str, model: str) -> List[Dict[str, Any]]:
    prec = "cpu_float32" if model.startswith("Baseline_") else "cuda_float64"
    out = []
    for s in SEEDS:
        k = f"{pair_id}::{model}::{prec}::seed_{s}"
        if k in records:
            out.append(records[k])
    return out


def summarize_model(records: Dict[str, Any], pair_id: str, model: str) -> Dict[str, Any]:
    rs = _get_recs(records, pair_id, model)
    if not rs:
        return {"n": 0}
    m = lambda f: float(statistics.mean(r[f] for r in rs))
    return {
        "n": len(rs),
        "acc_a_before": m("acc_a_before"),
        "acc_a_after": m("acc_a_after"),
        "forgetting": m("forgetting"),
        "acc_b_ab": m("acc_b_ab"),
        "acc_b_scratch": m("acc_b_scratch"),
        "acc_b_reset": m("acc_b_reset"),
        "acc_b_frozen_shared": m("acc_b_frozen_shared"),
        "joint": m("joint"),
        "aulc_ab": m("aulc_ab"),
        "aulc_scratch": m("aulc_scratch"),
        "delta_aulc_stats": paired_bootstrap_95ci([r["delta_aulc"] for r in rs]),
        "negative_transfer_count": int(sum(1 for r in rs if r["negative_transfer"])),
        "routing_entropy_after_b": float(statistics.mean(r.get("routing_metrics", {}).get("entropy_after_b", 0.0) for r in rs)),
        "routing_l1_shift": float(statistics.mean(r.get("routing_metrics", {}).get("l1_shift_a_to_b", 0.0) for r in rs)),
        "accounting": rs[0]["accounting"],
    }


def main() -> int:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    records = data["records"]
    models = sorted(set(k.split("::")[1] for k in records))
    print(f"Loaded {len(records)} confirmation records across {len(models)} models.")

    # NaN / Inf scan
    bad_vals = []
    for k, r in records.items():
        for f in ("acc_a_before", "acc_a_after", "acc_b_ab", "acc_b_scratch", "acc_b_frozen_shared", "delta_aulc", "joint"):
            v = float(r[f])
            if math.isnan(v) or math.isinf(v):
                bad_vals.append((k, f, v))

    summary: Dict[str, Dict[str, Any]] = {p: {} for p in PAIRS}
    for p in PAIRS:
        print(f"\n=== {p} ===")
        for m in models:
            s = summarize_model(records, p, m)
            summary[p][m] = s
            if s["n"] == 0:
                continue
            da = s["delta_aulc_stats"]
            print(
                f"  {m:<30} n={s['n']:2d} | A0={s['acc_a_before']:.3f} A1={s['acc_a_after']:.3f} "
                f"Fgt={s['forgetting']:+.3f} B_ab={s['acc_b_ab']:.3f} B_sc={s['acc_b_scratch']:.3f} "
                f"B_frz={s['acc_b_frozen_shared']:.3f} Joint={s['joint']:.3f} | "
                f"dAULC={da['mean']:+.4f} [{da['ci95_low']:+.4f},{da['ci95_high']:+.4f}] "
                f"pos={da['n_pos']}/{da['n']} negTr={s['negative_transfer_count']}/{s['n']} "
                f"H={s['routing_entropy_after_b']:.2f} dL1={s['routing_l1_shift']:.3f}"
            )

    # Evaluate frozen gates G1..G5
    gates: Dict[str, Any] = {}
    r4_p2 = summary["P2_Cap7_PartialConflict_Reuse"].get("R4_U4_BranchSpecific_2W", {})
    if r4_p2.get("n") == 10:
        da = r4_p2["delta_aulc_stats"]
        g1_checks = {
            "joint_ge_0.930": r4_p2["joint"] >= 0.930,
            "b_ab_ge_0.930": r4_p2["acc_b_ab"] >= 0.930,
            "forgetting_le_0.030": r4_p2["forgetting"] <= 0.030,
            "neg_transfer_le_3_of_10": r4_p2["negative_transfer_count"] <= 3,
            "b_frozen_shared_ge_0.850": r4_p2["acc_b_frozen_shared"] >= 0.850,
            "forward_transfer_mean_gt_0": da["mean"] > 0.0,
            "forward_transfer_pos_ge_7_of_10": da["n_pos"] >= 7,
        }
        gates["G1_P2_R4"] = {"pass": all(g1_checks.values()), "checks": g1_checks, "metrics": r4_p2}

    r4_p3 = summary["P3_TemporalSequence_OrderTransfer"].get("R4_U4_BranchSpecific_2W", {})
    if r4_p3.get("n") == 10:
        da = r4_p3["delta_aulc_stats"]
        g2_checks = {
            "joint_ge_0.900": r4_p3["joint"] >= 0.900,
            "a0_ge_0.880": r4_p3["acc_a_before"] >= 0.880,
            "b_ab_ge_0.920": r4_p3["acc_b_ab"] >= 0.920,
            "forgetting_le_0.050": r4_p3["forgetting"] <= 0.050,
            "b_frozen_shared_ge_0.850": r4_p3["acc_b_frozen_shared"] >= 0.850,
            "forward_transfer_mean_gt_0": da["mean"] > 0.0,
            "forward_transfer_pos_ge_7_of_10": da["n_pos"] >= 7,
        }
        gates["G2_P3_R4"] = {"pass": all(g2_checks.values()), "checks": g2_checks, "metrics": r4_p3}

    r2c_p1 = summary["P1_NonlinearXOR_TemporalShift"].get("R2C_K2_GidonDCaAP_2W", {})
    if r2c_p1.get("n") == 10:
        g3_checks = {"a0_ge_0.700": r2c_p1["acc_a_before"] >= 0.700}
        gates["G3_P1_R2C"] = {"pass": all(g3_checks.values()), "checks": g3_checks, "metrics": r2c_p1}

    u6_p2 = summary["P2_Cap7_PartialConflict_Reuse"].get("R3E_U6_Combined_DCaAP_2W", {})
    u6_p3 = summary["P3_TemporalSequence_OrderTransfer"].get("R3E_U6_Combined_DCaAP_2W", {})
    if u6_p2.get("n") == 10 and u6_p3.get("n") == 10:
        g4_checks = {
            "p2_entropy_le_1.20": u6_p2["routing_entropy_after_b"] <= 1.20,
            "p3_entropy_le_1.20": u6_p3["routing_entropy_after_b"] <= 1.20,
            "p2_l1_shift_ge_0.04": u6_p2["routing_l1_shift"] >= 0.04,
            "p3_l1_shift_ge_0.04": u6_p3["routing_l1_shift"] >= 0.04,
            "p2_joint_ge_0.880": u6_p2["joint"] >= 0.880,
            "p3_delta_aulc_ge_0.030": u6_p3["delta_aulc_stats"]["mean"] >= 0.030,
        }
        gates["G4_U6_Exploratory"] = {"pass": all(g4_checks.values()), "checks": g4_checks, "p2": u6_p2, "p3": u6_p3}

    cpu_ref = json.loads(CPU_REF_PATH.read_text(encoding="utf-8")) if CPU_REF_PATH.exists() else []
    g5_checks = {
        "zero_nans": len(bad_vals) == 0,
        "cpu_ref_checked": len(cpu_ref) > 0,
        "cpu_ref_max_diff_le_1e12": all(x["max_abs_diff"] <= 1e-12 for x in cpu_ref) if cpu_ref else False,
    }
    gates["G5_Hygiene_Numeric"] = {"pass": all(g5_checks.values()), "checks": g5_checks, "cpu_ref": cpu_ref}

    print("\n=== FROZEN GATE VERDICTS ===")
    for gname, g in gates.items():
        print(f"  {gname}: {'PASS' if g['pass'] else 'FAIL'} | {g['checks']}")

    EVAL_OUT.write_text(json.dumps({"summary": summary, "gates": gates, "bad_vals": bad_vals}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
