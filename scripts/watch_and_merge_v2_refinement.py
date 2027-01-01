"""Watches seeds 62009-62013 and merges powered n=8 H2H + n=3 preregistered refinement contrasts.

Replaces the invalid 2027-01-01 run on consumed seeds 62004-62008 (misconfigured Anchor);
see the amendment in docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_PREREG_20270101.md.
The head-to-head combines a seed only if its Anchor config equals the benchmark best-arm
config field by field (arm label "name" excluded).
"""
from __future__ import annotations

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
from unified_neuron_synapse.experimental.phase6_shd_v2 import (
    SHD_V2_BENCHMARK_BEST_ARM_NAME,
    shd_v2_config_differences,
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
    work_dir = REPO.parent / "_phase6_shd_v2"
    fresh_seeds = [62009, 62010, 62011, 62012, 62013]
    ref_seeds = [62009, 62010, 62011]
    consumed_seeds = [62004, 62005, 62006, 62007, 62008]
    prev_doc_path = REPO / "docs" / "validation" / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.json"
    out_json = REPO / "docs" / "validation" / "V0_8_0_PHASE6_SHD_V2_REFINEMENT_62009_62013.json"
    final_marker = work_dir / "V0_8_0_PHASE6_SHD_V2_REFINEMENT_62009_62013.DONE"

    t0 = time.time()
    print("[REF-MERGER] Watching seeds 62009-62013...", flush=True)
    while True:
        done = [s for s in fresh_seeds if (work_dir / f"V0_8_0_PHASE6_SHD_V2_REF_SEED_{s}.DONE").exists()]
        if len(done) == len(fresh_seeds):
            print("[REF-MERGER] All 5 fresh seeds (62009-62013) complete! Merging...", flush=True)
            break
        time.sleep(30)

    prev = json.loads(prev_doc_path.read_text(encoding="utf-8"))
    per_seed_fresh = {
        str(s): json.loads((work_dir / f"V0_8_0_PHASE6_SHD_V2_REF_SEED_{s}.json").read_text(encoding="utf-8"))["record"]
        for s in fresh_seeds
    }

    # Config identity guard: every Anchor entering the H2H must equal the benchmark best-arm
    # config field by field (label "name" excluded). Seeds that differ are excluded and reported.
    anchor_name = "Anchor_Step4_NMDA_DivNorm_Eprop"
    reference_cfg = prev["per_seed"]["62001"]["uan_v2"][SHD_V2_BENCHMARK_BEST_ARM_NAME]["config"]
    config_check: Dict[str, Any] = {"reference": "62001 " + SHD_V2_BENCHMARK_BEST_ARM_NAME, "seeds": {}}
    for s_ in (62001, 62002, 62003):
        d = shd_v2_config_differences(reference_cfg, prev["per_seed"][str(s_)]["uan_v2"][SHD_V2_BENCHMARK_BEST_ARM_NAME]["config"])
        config_check["seeds"][str(s_)] = {"identical_to_reference": not d, "differences": d}
    for s_ in fresh_seeds:
        d = shd_v2_config_differences(reference_cfg, per_seed_fresh[str(s_)]["uan_v2"][anchor_name]["config"])
        config_check["seeds"][str(s_)] = {"identical_to_reference": not d, "differences": d}
    base_seeds = [s_ for s_ in (62001, 62002, 62003) if config_check["seeds"][str(s_)]["identical_to_reference"]]
    fresh_identical = [s_ for s_ in fresh_seeds if config_check["seeds"][str(s_)]["identical_to_reference"]]
    config_check["excluded_seeds"] = [s_ for s_ in (62001, 62002, 62003, *fresh_seeds) if not config_check["seeds"][str(s_)]["identical_to_reference"]]
    if not base_seeds:
        raise SystemExit("[REF-MERGER] No benchmark seed matches the reference best-arm config; refusing to merge.")

    # Combine H2H (62001-62003 + identical-config fresh seeds from 62009-62013)
    all_seeds = base_seeds + fresh_identical
    anchor_accs_8, trf_accs_8, lstm_accs_8, lt_accs_8, lc_accs_8 = [], [], [], [], []
    for s in all_seeds:
        ss = str(s)
        if s <= 62003:
            anchor_accs_8.append(prev["per_seed"][ss]["uan_v2"]["Step4_AdEx_RecPV_NMDA_DivNorm_Eprop"]["test_acc"])
            b = prev["per_seed"][ss]["baselines"]
        else:
            anchor_accs_8.append(per_seed_fresh[ss]["uan_v2"]["Anchor_Step4_NMDA_DivNorm_Eprop"]["test_acc"])
            b = per_seed_fresh[ss]["baselines"]
        trf_accs_8.append(b["Transformer_ParamMatched"]["test_acc"])
        lstm_accs_8.append(b["LSTM_ParamMatched"]["test_acc"])
        lt_accs_8.append(b["Linear_Timing"]["test_acc"])
        lc_accs_8.append(b["Linear_Count"]["test_acc"])

    h2h_8 = {
        "seeds": all_seeds,
        "Anchor_Step4_NMDA_DivNorm_Eprop": mean_ci95(anchor_accs_8),
        "Transformer_ParamMatched": mean_ci95(trf_accs_8),
        "LSTM_ParamMatched": mean_ci95(lstm_accs_8),
        "Linear_Timing": mean_ci95(lt_accs_8),
        "Linear_Count": mean_ci95(lc_accs_8),
        "paired_contrasts_holm": run_contrasts([
            ("Anchor_vs_Transformer", [a - b for a, b in zip(anchor_accs_8, trf_accs_8)]),
            ("Anchor_vs_LSTM", [a - b for a, b in zip(anchor_accs_8, lstm_accs_8)]),
            ("Anchor_vs_LinearTiming", [a - b for a, b in zip(anchor_accs_8, lt_accs_8)]),
            ("Anchor_vs_LinearCount", [a - b for a, b in zip(anchor_accs_8, lc_accs_8)]),
        ]),
    }

    # Fresh-only H2H (identical-config seeds from 62009-62013, zero peeking)
    fresh_anchor = [per_seed_fresh[str(s_)]["uan_v2"][anchor_name]["test_acc"] for s_ in fresh_identical]
    def fresh_base(key: str) -> List[float]:
        return [per_seed_fresh[str(s_)]["baselines"][key]["test_acc"] for s_ in fresh_identical]
    h2h_5_fresh = {
        "seeds": fresh_identical,
        "Anchor_Step4_NMDA_DivNorm_Eprop": mean_ci95(fresh_anchor),
        "Transformer_ParamMatched": mean_ci95(fresh_base("Transformer_ParamMatched")),
        "LSTM_ParamMatched": mean_ci95(fresh_base("LSTM_ParamMatched")),
        "Linear_Timing": mean_ci95(fresh_base("Linear_Timing")),
        "Linear_Count": mean_ci95(fresh_base("Linear_Count")),
        "paired_contrasts_holm": run_contrasts([
            ("Anchor_vs_Transformer_fresh", [a - b for a, b in zip(fresh_anchor, fresh_base("Transformer_ParamMatched"))]),
            ("Anchor_vs_LSTM_fresh", [a - b for a, b in zip(fresh_anchor, fresh_base("LSTM_ParamMatched"))]),
            ("Anchor_vs_LinearTiming_fresh", [a - b for a, b in zip(fresh_anchor, fresh_base("Linear_Timing"))]),
            ("Anchor_vs_LinearCount_fresh", [a - b for a, b in zip(fresh_anchor, fresh_base("Linear_Count"))]),
        ]),
    }

    # Refinement matrix on fresh n=3 (62009-62011)
    ref_arms = [
        "Anchor_Step4_NMDA_DivNorm_Eprop",
        "RefA_AuditorySTD_Eprop",
        "RefB_SoftBounds_Homeostasis_Eprop",
        "RefAB_Combined_Eprop",
        "RefAB_Combined_Frozen",
    ]
    ref_summary: Dict[str, Any] = {}
    for arm in ref_arms:
        accs = [per_seed_fresh[str(s)]["uan_v2"][arm]["test_acc"] for s in ref_seeds]
        uns = [per_seed_fresh[str(s)]["uan_v2"][arm]["unseen_speaker_acc"] for s in ref_seeds]
        xlg = [per_seed_fresh[str(s)]["uan_v2"][arm]["cross_language_error_frac"] for s in ref_seeds]
        zspk = [per_seed_fresh[str(s)]["uan_v2"][arm]["test_acc_spikes_zeroed"] for s in ref_seeds]
        spks = [per_seed_fresh[str(s)]["uan_v2"][arm]["mean_output_spikes"] for s in ref_seeds]
        sils = [per_seed_fresh[str(s)]["uan_v2"][arm]["silent_trial_rate"] for s in ref_seeds]
        maxdw = [per_seed_fresh[str(s)]["uan_v2"][arm]["w_in_max_abs_dw"] for s in ref_seeds]
        ref_summary[arm] = {
            "test_acc": mean_ci95(accs),
            "per_seed_test_acc": accs,
            "unseen_speaker_acc": mean_ci95(uns),
            "cross_language_error_frac": mean_ci95(xlg),
            "test_acc_spikes_zeroed": mean_ci95(zspk),
            "mean_output_spikes": mean_ci95(spks),
            "silent_trial_rate": mean_ci95(sils),
            "w_in_max_abs_dw": mean_ci95(maxdw),
            "total_oob_events": sum(per_seed_fresh[str(s)]["uan_v2"][arm]["oob_events"] for s in ref_seeds),
        }

    ref_contrasts = run_contrasts([
        ("RefA_AuditorySTD_vs_Anchor", [per_seed_fresh[str(s)]["uan_v2"]["RefA_AuditorySTD_Eprop"]["test_acc"] - per_seed_fresh[str(s)]["uan_v2"]["Anchor_Step4_NMDA_DivNorm_Eprop"]["test_acc"] for s in ref_seeds]),
        ("RefB_SoftBoundsHomeo_vs_Anchor", [per_seed_fresh[str(s)]["uan_v2"]["RefB_SoftBounds_Homeostasis_Eprop"]["test_acc"] - per_seed_fresh[str(s)]["uan_v2"]["Anchor_Step4_NMDA_DivNorm_Eprop"]["test_acc"] for s in ref_seeds]),
        ("RefAB_Combined_vs_Anchor", [per_seed_fresh[str(s)]["uan_v2"]["RefAB_Combined_Eprop"]["test_acc"] - per_seed_fresh[str(s)]["uan_v2"]["Anchor_Step4_NMDA_DivNorm_Eprop"]["test_acc"] for s in ref_seeds]),
        ("RefAB_Combined_Eprop_vs_Frozen", [per_seed_fresh[str(s)]["uan_v2"]["RefAB_Combined_Eprop"]["test_acc"] - per_seed_fresh[str(s)]["uan_v2"]["RefAB_Combined_Frozen"]["test_acc"] for s in ref_seeds]),
    ])

    final_doc = {
        "phase": "v0.8.0-phase6-shd-v2-powered-h2h-and-refinements",
        "preregistration_doc": "docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_PREREG_20270101.md",
        "fresh_seeds": fresh_seeds,
        "consumed_seeds_not_reused": consumed_seeds,
        "h2h_config_identity_check": config_check,
        "combined_h2h_seeds": all_seeds,
        "refinement_seeds": ref_seeds,
        "n_train": 600,
        "n_test": 600,
        "epochs": 12,
        "precision_mode": "cpu_float64",
        "earlier_larger_budget_baseline_context": {
            "source_ledger_entry": 73,
            "seeds": [61001, 61002, 61003, 61004, 61005],
            "split": "1000 tr / 400 te, 25 epochs BPTT",
            "Transformer_5seed_mean": 0.6480,
            "LSTM_5seed_mean": 0.6400,
            "note": "Reported explicitly so 12-ep 600/600 parameter-matched wins are not overstated against larger-budget BPTT baselines."
        },
        "powered_h2h_combined_n8": h2h_8,
        "powered_h2h_fresh_n5": h2h_5_fresh,
        "refinements_n3_fresh": {"summary": ref_summary, "paired_contrasts_holm": ref_contrasts},
        "per_seed_fresh": per_seed_fresh,
        "merger_wait_wall_s": round(time.time() - t0, 2),
    }
    out_json.write_text(json.dumps(final_doc, indent=2), encoding="utf-8")
    final_marker.write_text(
        f"DONE merged_refinement_62009_62013 {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n",
        encoding="utf-8",
    )
    print(f"[REF-MERGER] MERGED & COMPLETE: {out_json}", flush=True)


if __name__ == "__main__":
    main()
