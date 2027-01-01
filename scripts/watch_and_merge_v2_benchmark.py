"""Watches PID 2704 (seed 62001) + workers (62002, 62003), stops PID 2704 ONLY after 62001 completes, and merges all 3 seeds."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from unified_neuron_synapse.experimental.phase6_shd import holm_bonferroni, paired_t_pvalue


def mean_ci95(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return {"mean": m, "sd": 0.0, "ci95_lo": m, "ci95_hi": m}
    sd = float(arr.std(ddof=1))
    t_crit = 4.3027 if len(arr) == 3 else (2.7764 if len(arr) == 5 else 1.96)
    half = t_crit * sd / math.sqrt(len(arr))
    return {"mean": m, "sd": sd, "ci95_lo": m - half, "ci95_hi": m + half}


def main() -> None:
    work_dir = REPO.parent / "_phase6_shd_v2"
    ckpt_2704 = work_dir / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.ckpt.json"
    s62001_json = work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62001.json"
    s62001_done = work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62001.DONE"
    s62002_json = work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62002.json"
    s62002_done = work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62002.DONE"
    s62003_json = work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62003.json"
    s62003_done = work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62003.DONE"

    out_json = REPO / "docs" / "validation" / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.json"
    final_marker = work_dir / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.DONE"

    expected_arms = [
        "Step2_AdEx_SpikeOnly_Frozen",
        "Step3_AdEx_SpikeOnly_Eprop",
        "Step4_AdEx_RecPV_Frozen",
        "Step4_AdEx_RecPV_Eprop",
        "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop",
    ]
    pid_2704 = 2704
    stopped_2704 = False
    t_start = time.time()

    print(f"[MERGER] Watching PID {pid_2704} (62001) + workers (62002, 62003)...", flush=True)
    while True:
        # Step 1: Check if 62001 is complete inside PID 2704's checkpoint
        if not s62001_done.exists() and ckpt_2704.exists():
            try:
                ck = json.loads(ckpt_2704.read_text(encoding="utf-8"))
                rec1 = ck.get("seeds_done_partial", {}).get("62001", {})
                arms_ok = all(a in rec1.get("uan_v2", {}) for a in expected_arms)
                base_ok = len(rec1.get("baselines", {})) == 4
                if arms_ok and base_ok:
                    s62001_json.write_text(json.dumps({"seed": 62001, "record": rec1}, indent=2), encoding="utf-8")
                    s62001_done.write_text(f"DONE seed=62001 extracted_from_pid_2704 {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n", encoding="utf-8")
                    print("[MERGER] Seed 62001 COMPLETE & SAVED. Stopping PID 2704 cleanly so it does not duplicate 62002/62003.", flush=True)
                    if not stopped_2704:
                        subprocess.run(["taskkill", "/PID", str(pid_2704), "/F"], check=False, capture_output=True)
                        stopped_2704 = True
            except Exception as e:
                print(f"[MERGER] Transient read warning on ckpt_2704: {e}", flush=True)

        if s62001_done.exists() and s62002_done.exists() and s62003_done.exists():
            print("[MERGER] All 3 seeds (62001, 62002, 62003) complete! Merging...", flush=True)
            break
        time.sleep(30)

    seeds = [62001, 62002, 62003]
    per_seed = {
        "62001": json.loads(s62001_json.read_text(encoding="utf-8"))["record"],
        "62002": json.loads(s62002_json.read_text(encoding="utf-8"))["record"],
        "62003": json.loads(s62003_json.read_text(encoding="utf-8"))["record"],
    }

    summary: Dict[str, Any] = {"uan_v2": {}, "baselines": {}, "paired_contrasts": {}}
    for arm_name in expected_arms:
        accs = [per_seed[str(s)]["uan_v2"][arm_name]["test_acc"] for s in seeds]
        z_accs = [per_seed[str(s)]["uan_v2"][arm_name]["test_acc_spikes_zeroed"] for s in seeds]
        unseens = [per_seed[str(s)]["uan_v2"][arm_name]["unseen_speaker_acc"] for s in seeds]
        xlangs = [per_seed[str(s)]["uan_v2"][arm_name]["cross_language_error_frac"] for s in seeds]
        spks = [per_seed[str(s)]["uan_v2"][arm_name]["mean_output_spikes"] for s in seeds]
        sils = [per_seed[str(s)]["uan_v2"][arm_name]["silent_trial_rate"] for s in seeds]
        dws = [per_seed[str(s)]["uan_v2"][arm_name]["w_in_mean_abs_dw"] for s in seeds]
        summary["uan_v2"][arm_name] = {
            "accounting": per_seed["62001"]["uan_v2"][arm_name]["accounting"],
            "test_acc": mean_ci95(accs),
            "test_acc_spikes_zeroed": mean_ci95(z_accs),
            "unseen_speaker_acc": mean_ci95(unseens),
            "cross_language_error_frac": mean_ci95(xlangs),
            "mean_output_spikes": mean_ci95(spks),
            "silent_trial_rate": mean_ci95(sils),
            "w_in_mean_abs_dw": mean_ci95(dws),
            "total_oob_events": sum(per_seed[str(s)]["uan_v2"][arm_name]["oob_events"] for s in seeds),
        }

    for bname in ("Linear_Count", "Linear_Timing", "LSTM_ParamMatched", "Transformer_ParamMatched"):
        accs = [per_seed[str(s)]["baselines"][bname]["test_acc"] for s in seeds]
        summary["baselines"][bname] = {"test_acc": mean_ci95(accs)}

    contrast_pairs = [
        ("Step3_Eprop_vs_Step2_Frozen", "Step3_AdEx_SpikeOnly_Eprop", "Step2_AdEx_SpikeOnly_Frozen"),
        ("Step4_RecPV_Eprop_vs_Step4_RecPV_Frozen", "Step4_AdEx_RecPV_Eprop", "Step4_AdEx_RecPV_Frozen"),
        ("Step4_RecPV_Eprop_vs_Step3_Eprop", "Step4_AdEx_RecPV_Eprop", "Step3_AdEx_SpikeOnly_Eprop"),
        ("Step4_NMDA_DivNorm_vs_Step4_RecPV_Eprop", "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop", "Step4_AdEx_RecPV_Eprop"),
    ]
    raw_ps, c_items = [], []
    for cname, a, b in contrast_pairs:
        diffs = [per_seed[str(s)]["uan_v2"][a]["test_acc"] - per_seed[str(s)]["uan_v2"][b]["test_acc"] for s in seeds]
        t_stat, p_val = paired_t_pvalue(diffs)
        raw_ps.append(p_val)
        c_items.append((cname, diffs, t_stat, p_val))
    holm_ps = holm_bonferroni(raw_ps)
    for (cname, diffs, t_stat, p_val), ph in zip(c_items, holm_ps):
        summary["paired_contrasts"][cname] = {
            "per_seed_diffs": diffs,
            "diff_stats": mean_ci95(diffs),
            "t_stat": t_stat,
            "p_raw": p_val,
            "p_holm": ph,
        }

    final_doc = {
        "phase": "v0.8.0-phase6-shd-v2-rebuild-benchmark",
        "seeds": seeds,
        "n_train": 600,
        "n_test": 600,
        "binomial_se_at_50pct": round(math.sqrt(0.25 / 600), 4),
        "epochs": 12,
        "batch_size": 32,
        "precision_mode": "cpu_float64",
        "merged_from_parallel_workers": True,
        "merger_wait_wall_s": round(time.time() - t_start, 2),
        "summary": summary,
        "per_seed": per_seed,
    }
    out_json.write_text(json.dumps(final_doc, indent=2), encoding="utf-8")
    final_marker.write_text(f"DONE merged_62001_62002_62003 {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n", encoding="utf-8")
    print(f"[MERGER] MERGED & COMPLETE: {out_json}", flush=True)


if __name__ == "__main__":
    main()
