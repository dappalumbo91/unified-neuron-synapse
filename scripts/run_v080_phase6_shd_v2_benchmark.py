"""Detached Phase 6 SHD v2 Benchmark (Fresh Seeds 62001-62003, CPU float64).

Runs the 4-step audit-driven rebuild progression (Frozen vs e-prop Learning + Spikes-Zeroed
checks) alongside fair parameter-matched baselines (Linear, LSTM, Transformer) on the exact
same SHD splits and training epochs, with seed-level Holm-Bonferroni statistics, unseen-speaker
accuracy, and cross-language error reporting.

Writes per-arm incremental checkpoints, final JSON report, and a .DONE marker file.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

torch.set_num_threads(2)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from unified_neuron_synapse.experimental.phase6_shd import (
    bin_shd_spikes,
    build_param_matched_lstm,
    build_param_matched_transformer,
    downsample_binned_for_seq_baseline,
    fit_eval_linear_count_baseline,
    fit_eval_linear_timing_baseline,
    holm_bonferroni,
    load_shd_split,
    paired_t_pvalue,
    train_eval_torch_baseline,
)
from unified_neuron_synapse.experimental.phase6_shd_v2 import Phase6SHDV2Config, train_eval_shd_v2


def find_shd_files(shd_dir: Path) -> tuple[Path, Path]:
    tr = next(shd_dir / f for f in ("shd_train.h5", "shd_train.h5.gz", "shd_train.npz") if (shd_dir / f).exists())
    te = next(shd_dir / f for f in ("shd_test.h5", "shd_test.h5.gz", "shd_test.npz") if (shd_dir / f).exists())
    return tr, te


def mean_ci95(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return {"mean": m, "sd": 0.0, "ci95_lo": m, "ci95_hi": m}
    sd = float(arr.std(ddof=1))
    # t_0.975 for df = n-1 (df=2 -> 4.303, df=4 -> 2.776)
    t_crit = 4.3027 if len(arr) == 3 else (2.7764 if len(arr) == 5 else 1.96)
    half = t_crit * sd / math.sqrt(len(arr))
    return {"mean": m, "sd": sd, "ci95_lo": m - half, "ci95_hi": m + half}


def main() -> None:
    t_start = time.time()
    shd_dir = REPO.parent / "datasets" / "shd"
    work_dir = REPO.parent / "_phase6_shd_v2"
    work_dir.mkdir(parents=True, exist_ok=True)

    out_json = REPO / "docs" / "validation" / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.json"
    ckpt_json = work_dir / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.ckpt.json"
    marker = work_dir / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.DONE"

    seeds = [62001, 62002, 62003]
    n_train = 600
    n_test = 600  # Binomial SE = 2.0 pp at p=0.5 (3x tighter than 60 trials)
    epochs = 12
    batch_size = 32

    tr_path, te_path = find_shd_files(shd_dir)

    arm_specs = [
        (
            "Step2_AdEx_SpikeOnly_Frozen",
            dict(
                ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
                credit_mode="frozen", eta_syn=0.0, recurrence_pv_enabled=False,
            ),
        ),
        (
            "Step3_AdEx_SpikeOnly_Eprop",
            dict(
                ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
                credit_mode="eprop_symmetric", eta_syn=0.03, recurrence_pv_enabled=False,
            ),
        ),
        (
            "Step4_AdEx_RecPV_Frozen",
            dict(
                ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
                credit_mode="frozen", eta_syn=0.0, recurrence_pv_enabled=True,
                g_bar_pve_total_nS=14.0,
            ),
        ),
        (
            "Step4_AdEx_RecPV_Eprop",
            dict(
                ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
                credit_mode="eprop_symmetric", eta_syn=0.03, recurrence_pv_enabled=True,
                g_bar_pve_total_nS=14.0,
            ),
        ),
        (
            "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop",
            dict(
                ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
                credit_mode="eprop_symmetric", eta_syn=0.03, recurrence_pv_enabled=True,
                g_bar_pve_total_nS=14.0, nmda_enabled=True, input_divisive_norm=True,
            ),
        ),
    ]

    per_seed: Dict[str, Any] = {}
    for seed in seeds:
        print(f"=== SEED {seed} (n_train={n_train}, n_test={n_test}, epochs={epochs}) ===", flush=True)
        tr_s = load_shd_split(tr_path, max_samples=n_train, seed=seed)
        te_s = load_shd_split(te_path, max_samples=n_test, seed=seed)
        Xtr = np.stack([np.clip(bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0], 0, 255).astype(np.uint8) for s in tr_s], axis=0)
        Xte = np.stack([np.clip(bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0], 0, 255).astype(np.uint8) for s in te_s], axis=0)
        ytr = np.array([s.label for s in tr_s], dtype=np.int64)
        yte = np.array([s.label for s in te_s], dtype=np.int64)
        spk_tr = np.array([s.speaker for s in tr_s], dtype=np.int64)
        spk_te = np.array([s.speaker for s in te_s], dtype=np.int64)

        seed_rec: Dict[str, Any] = {"uan_v2": {}, "baselines": {}}

        # Run UAN v2 arms
        for arm_name, kw in arm_specs:
            t0 = time.time()
            cfg = Phase6SHDV2Config(name=arm_name, **kw)
            res = train_eval_shd_v2(
                cfg, seed=seed, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte,
                test_speakers=spk_te, train_speakers=spk_tr, epochs=epochs, batch_size=batch_size,
            )
            res["wall_s"] = round(time.time() - t0, 2)
            seed_rec["uan_v2"][arm_name] = res
            print(
                f"  [{seed}] {arm_name}: acc={res['test_acc']:.4f}, zero_spk={res['test_acc_spikes_zeroed']:.4f}, "
                f"unseen={res['unseen_speaker_acc']:.4f}, xlang_err={res['cross_language_error_frac']:.3f}, "
                f"spk={res['mean_output_spikes']:.1f}, sil={res['silent_trial_rate']:.3f}, "
                f"|dw|={res['w_in_mean_abs_dw']:.4f}, oob={res['oob_events']}, wall={res['wall_s']}s",
                flush=True,
            )
            per_seed[str(seed)] = seed_rec
            with open(ckpt_json, "w", encoding="utf-8") as f:
                json.dump({"seeds_done_partial": per_seed}, f, indent=2)

        # Fair baselines on exact same split & epochs (param-matched to UAN v2 stored params)
        target_params = seed_rec["uan_v2"]["Step4_AdEx_RecPV_Eprop"]["accounting"]["stored_trainable_params"]
        Xtr_seq = downsample_binned_for_seq_baseline(Xtr.astype(np.float64), seq_len=50, freq_dim=70)
        Xte_seq = downsample_binned_for_seq_baseline(Xte.astype(np.float64), seq_len=50, freq_dim=70)

        lin_cnt = fit_eval_linear_count_baseline(Xtr.astype(np.float64), ytr, Xte.astype(np.float64), yte, num_classes=20)
        lin_tim = fit_eval_linear_timing_baseline(Xtr.astype(np.float64), ytr, Xte.astype(np.float64), yte, num_classes=20, num_time_bins=5)
        lstm_m = build_param_matched_lstm(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
        lstm_res = train_eval_torch_baseline(lstm_m, Xtr_seq, ytr, Xte_seq, yte, epochs=epochs, batch_size=batch_size, seed=seed)
        trf_m = build_param_matched_transformer(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
        trf_res = train_eval_torch_baseline(trf_m, Xtr_seq, ytr, Xte_seq, yte, epochs=epochs, batch_size=batch_size, seed=seed)

        seed_rec["baselines"] = {
            "Linear_Count": lin_cnt,
            "Linear_Timing": lin_tim,
            "LSTM_ParamMatched": lstm_res,
            "Transformer_ParamMatched": trf_res,
        }
        print(
            f"  [{seed}] Baselines ({epochs} ep): LinCnt={lin_cnt['test_acc']:.4f}, LinTim={lin_tim['test_acc']:.4f}, "
            f"LSTM={lstm_res['test_acc']:.4f}, Transf={trf_res['test_acc']:.4f}",
            flush=True,
        )
        per_seed[str(seed)] = seed_rec
        with open(ckpt_json, "w", encoding="utf-8") as f:
            json.dump({"seeds_done_partial": per_seed}, f, indent=2)

    # Aggregate summary & paired Holm-Bonferroni contrasts
    summary: Dict[str, Any] = {"uan_v2": {}, "baselines": {}, "paired_contrasts": {}}
    for arm_name, _ in arm_specs:
        accs = [per_seed[str(s)]["uan_v2"][arm_name]["test_acc"] for s in seeds]
        z_accs = [per_seed[str(s)]["uan_v2"][arm_name]["test_acc_spikes_zeroed"] for s in seeds]
        unseens = [per_seed[str(s)]["uan_v2"][arm_name]["unseen_speaker_acc"] for s in seeds]
        xlangs = [per_seed[str(s)]["uan_v2"][arm_name]["cross_language_error_frac"] for s in seeds]
        spks = [per_seed[str(s)]["uan_v2"][arm_name]["mean_output_spikes"] for s in seeds]
        sils = [per_seed[str(s)]["uan_v2"][arm_name]["silent_trial_rate"] for s in seeds]
        dws = [per_seed[str(s)]["uan_v2"][arm_name]["w_in_mean_abs_dw"] for s in seeds]
        summary["uan_v2"][arm_name] = {
            "accounting": per_seed[str(seeds[0])]["uan_v2"][arm_name]["accounting"],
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

    # Key paired contrasts (seeds as unit) + Holm-Bonferroni correction
    contrast_pairs = [
        ("Step3_Eprop_vs_Step2_Frozen", "Step3_AdEx_SpikeOnly_Eprop", "Step2_AdEx_SpikeOnly_Frozen"),
        ("Step4_RecPV_Eprop_vs_Step4_RecPV_Frozen", "Step4_AdEx_RecPV_Eprop", "Step4_AdEx_RecPV_Frozen"),
        ("Step4_RecPV_Eprop_vs_Step3_Eprop", "Step4_AdEx_RecPV_Eprop", "Step3_AdEx_SpikeOnly_Eprop"),
        ("Step4_NMDA_DivNorm_vs_Step4_RecPV_Eprop", "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop", "Step4_AdEx_RecPV_Eprop"),
    ]
    raw_ps = []
    c_items = []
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
        "n_train": n_train,
        "n_test": n_test,
        "binomial_se_at_50pct": round(math.sqrt(0.25 / n_test), 4),
        "epochs": epochs,
        "batch_size": batch_size,
        "precision_mode": "cpu_float64",
        "total_wall_s": round(time.time() - t_start, 2),
        "summary": summary,
        "per_seed": per_seed,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_doc, f, indent=2)
    with open(marker, "w", encoding="utf-8") as f:
        f.write(f"DONE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} wall={final_doc['total_wall_s']}s\n")
    print("BENCHMARK_COMPLETE:", out_json, flush=True)


if __name__ == "__main__":
    main()
