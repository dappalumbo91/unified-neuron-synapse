"""Watches Phase 6 SHD v2 biological credit-assignment seeds and merges Holm-corrected contrasts.

Writes a single final JSON report and a single final .DONE marker once all preregistered seeds complete.
See docs/validation/V0_8_0_PHASE6_SHD_V2_CREDIT_ASSIGNMENT_PREREG_20270101.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from unified_neuron_synapse.experimental.phase6_shd import holm_bonferroni, paired_t_pvalue
from unified_neuron_synapse.experimental.phase6_shd_v2 import shd_v2_config_differences
from unified_neuron_synapse.experimental.phase6_shd_v2_credit import (
    ANCHOR_PROFILE_OVERRIDES,
    build_credit_assignment_arms,
)


def mean_ci95(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return {"mean": m, "sd": 0.0, "ci95_lo": m, "ci95_hi": m}
    sd = float(arr.std(ddof=1))
    t_map = {3: 4.3027, 4: 3.1824, 5: 2.7764, 6: 2.5706, 7: 2.4469, 8: 2.3646}
    t_crit = t_map.get(len(arr), 1.96)
    half = t_crit * sd / math.sqrt(len(arr))
    return {"mean": m, "sd": sd, "ci95_lo": m - half, "ci95_hi": m + half}


def run_contrasts(pairs: List[tuple[str, List[float]]]) -> Dict[str, Any]:
    raw_ps, items = [], []
    for name, diffs in pairs:
        t_stat, p_val = paired_t_pvalue(diffs)
        raw_ps.append(p_val)
        items.append((name, diffs, t_stat, p_val))
    holm_ps = holm_bonferroni(raw_ps)
    out: Dict[str, Any] = {}
    for (name, diffs, t_stat, p_val), ph in zip(items, holm_ps):
        out[name] = {
            "n_seeds": len(diffs),
            "per_seed_diffs": [round(x, 6) for x in diffs],
            "diff_stats": mean_ci95(diffs),
            "t_stat": t_stat,
            "p_raw": p_val,
            "p_holm": ph,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch & merge Phase 6 SHD v2 credit-assignment seeds.")
    parser.add_argument("--seeds", default="64001,64002,64003,64004,64005")
    parser.add_argument("--anchor-profile", default="benchmark_best", choices=sorted(ANCHOR_PROFILE_OVERRIDES))
    parser.add_argument("--poll-s", type=float, default=30.0)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    seed_tag = f"{min(seeds)}_{max(seeds)}"
    work_dir = REPO.parent / "_phase6_shd_v2_credit"
    out_json = REPO / "docs" / "validation" / f"V0_8_0_PHASE6_SHD_V2_CREDIT_{seed_tag}.json"
    final_marker = work_dir / f"V0_8_0_PHASE6_SHD_V2_CREDIT_{seed_tag}.DONE"

    t0 = time.time()
    print(f"[CREDIT-MERGER] Watching seeds {seeds} (profile={args.anchor_profile})...", flush=True)
    while True:
        done = [s for s in seeds if (work_dir / f"V0_8_0_PHASE6_SHD_V2_CREDIT_SEED_{s}.DONE").exists()]
        if len(done) == len(seeds):
            print(f"[CREDIT-MERGER] All {len(seeds)} seeds complete! Merging...", flush=True)
            break
        time.sleep(args.poll_s)

    per_seed = {
        str(s): json.loads((work_dir / f"V0_8_0_PHASE6_SHD_V2_CREDIT_SEED_{s}.json").read_text(encoding="utf-8"))["record"]
        for s in seeds
    }

    expected_arms = {c.name: c.to_dict() for c in build_credit_assignment_arms(args.anchor_profile)}  # type: ignore[arg-type]
    config_check: Dict[str, Any] = {"anchor_profile": args.anchor_profile, "seeds": {}, "all_identical": True}
    for s in seeds:
        s_diffs = {}
        for arm_name, ref_cfg in expected_arms.items():
            got_cfg = per_seed[str(s)]["arms"][arm_name]["config"]
            d = shd_v2_config_differences(ref_cfg, got_cfg)
            implementation = per_seed[str(s)]["arms"][arm_name].get("credit_implementation")
            if implementation != "2027-01-01-matched-soma-control":
                d["credit_implementation"] = ["2027-01-01-matched-soma-control", implementation]
            if d:
                s_diffs[arm_name] = d
                config_check["all_identical"] = False
        config_check["seeds"][str(s)] = {"identical": not s_diffs, "differences": s_diffs}
    if not config_check["all_identical"]:
        raise SystemExit(f"[CREDIT-MERGER] Config mismatch detected: {json.dumps(config_check, indent=2)}")

    summary: Dict[str, Any] = {}
    for arm_name in expected_arms:
        accs = [per_seed[str(s)]["arms"][arm_name]["test_acc"] for s in seeds]
        unseen = [per_seed[str(s)]["arms"][arm_name]["unseen_speaker_acc"] for s in seeds if per_seed[str(s)]["arms"][arm_name]["unseen_speaker_acc"] is not None]
        spks = [per_seed[str(s)]["arms"][arm_name]["mean_output_spikes"] for s in seeds]
        sils = [per_seed[str(s)]["arms"][arm_name]["silent_trial_rate"] for s in seeds]
        zeros = [per_seed[str(s)]["arms"][arm_name]["test_acc_spikes_zeroed"] for s in seeds]
        oobs = sum(int(per_seed[str(s)]["arms"][arm_name]["oob_events"]) for s in seeds)
        nonf = sum(int(per_seed[str(s)]["arms"][arm_name]["nonfinite_events"]) for s in seeds)
        arm_sum: Dict[str, Any] = {
            "test_acc": mean_ci95(accs),
            "unseen_speaker_acc": mean_ci95(unseen) if unseen else None,
            "mean_output_spikes": mean_ci95(spks),
            "silent_trial_rate": mean_ci95(sils),
            "test_acc_spikes_zeroed": mean_ci95(zeros),
            "total_oob_events": oobs,
            "total_nonfinite_events": nonf,
            "accounting": per_seed[str(seeds[0])]["arms"][arm_name]["accounting"],
        }
        if "mean_burst_fraction" in per_seed[str(seeds[0])]["arms"][arm_name]:
            arm_sum["mean_burst_fraction"] = mean_ci95([per_seed[str(s)]["arms"][arm_name]["mean_burst_fraction"] for s in seeds])
            arm_sum["pathological_burst_fraction"] = mean_ci95([per_seed[str(s)]["arms"][arm_name]["pathological_burst_fraction"] for s in seeds])
        summary[arm_name] = arm_sum

    def diff(a: str, b: str) -> List[float]:
        return [per_seed[str(s)]["arms"][a]["test_acc"] - per_seed[str(s)]["arms"][b]["test_acc"] for s in seeds]

    contrasts = run_contrasts([
        ("D1_vs_Anchor", diff("D1_DendriticError", "Anchor_Eprop_Symmetric")),
        ("D1_vs_ShuffledFeedback", diff("D1_DendriticError", "Control_D1_ShuffledFeedback")),
        ("D1_vs_SomaDelivered", diff("D1_DendriticError", "Control_SomaDelivered")),
        ("D1_vs_Frozen", diff("D1_DendriticError", "Control_Frozen")),
        ("Burst_vs_Anchor", diff("Burst_Payeur", "Anchor_Eprop_Symmetric")),
        ("Burst_vs_Frozen", diff("Burst_Payeur", "Control_Frozen")),
        ("D1Burst_vs_Anchor", diff("D1_Burst_Combined", "Anchor_Eprop_Symmetric")),
        ("D1Burst_vs_D1", diff("D1_Burst_Combined", "D1_DendriticError")),
        ("D1Burst_vs_Burst", diff("D1_Burst_Combined", "Burst_Payeur")),
        ("RandomFA_vs_Anchor", diff("Control_Eprop_RandomFA", "Anchor_Eprop_Symmetric")),
        ("Anchor_vs_Frozen", diff("Anchor_Eprop_Symmetric", "Control_Frozen")),
    ])

    final_doc = {
        "phase": "v0.8.0-phase6-shd-v2-biological-credit-assignment",
        "preregistration_doc": "docs/validation/V0_8_0_PHASE6_SHD_V2_CREDIT_ASSIGNMENT_PREREG_20270101.md",
        "anchor_profile": args.anchor_profile,
        "seeds": seeds,
        "n_train": 600,
        "n_test": 600,
        "epochs": 12,
        "precision_mode": "cpu_float64",
        "config_identity_check": config_check,
        "summary": summary,
        "paired_contrasts_holm": contrasts,
        "per_seed": per_seed,
        "merger_wait_wall_s": round(time.time() - t0, 2),
    }
    out_json.write_text(json.dumps(final_doc, indent=2), encoding="utf-8")
    final_marker.write_text(
        f"DONE merged_credit_{seed_tag} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n",
        encoding="utf-8",
    )
    print(f"[CREDIT-MERGER] MERGED & COMPLETE: {out_json}", flush=True)


if __name__ == "__main__":
    main()
