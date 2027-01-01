#!/usr/bin/env python3
"""Paired Phase 6 SHD Refinement Ablation Runner (R1-R4 vs Baseline).

Runs paired comparisons of opt-in biologically grounded refinements (R1: E/I
shunting inhibition, R2: homeostatic synaptic scaling, R3: within-trial
divisive readout normalization, R4: combined) against the unmodified baseline
on fresh development seeds, reporting accuracy, stage tracing, silent rate,
spike counts, parameter accounting, and Holm-Bonferroni paired statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from unified_neuron_synapse.experimental.phase6_shd import (
    Phase6SHDConfig,
    Phase6SHDNetwork,
    bin_shd_spikes,
    evaluate_stage_tracing,
    holm_bonferroni,
    load_shd_split,
    make_speaker_val_split,
    paired_t_pvalue,
    validate_phase6_seed,
)

CONDITIONS: List[Tuple[str, Dict[str, Any]]] = [
    ("Baseline", {}),
    ("R1_EI_Inhibition", {"ei_inhibition_enabled": True}),
    ("R2_Homeostatic_Gain", {"homeostatic_gain_enabled": True}),
    ("R3_Divisive_Readout_Norm", {"readout_divisive_norm": True}),
    (
        "R4_Combined_R1_R2_R3",
        {
            "ei_inhibition_enabled": True,
            "homeostatic_gain_enabled": True,
            "readout_divisive_norm": True,
        },
    ),
]


def check_ram_floor(floor_gb: float) -> float:
    avail_gb = psutil.virtual_memory().available / (1024.0 ** 3)
    if avail_gb < floor_gb:
        raise RuntimeError(f"RAM guard triggered: {avail_gb:.2f} GB < {floor_gb:.2f} GB")
    return avail_gb


def stratified_subsample(samples: List[Any], max_n: int, rng: np.random.Generator) -> List[Any]:
    if max_n <= 0 or len(samples) <= max_n:
        return list(samples)
    by_lbl: Dict[int, List[Any]] = defaultdict(list)
    for s in samples:
        by_lbl[int(s.label)].append(s)
    out: List[Any] = []
    per_cls = max(1, max_n // len(by_lbl))
    for lbl in sorted(by_lbl.keys()):
        grp = by_lbl[lbl]
        idx = rng.choice(len(grp), size=min(per_cls, len(grp)), replace=False)
        for i in idx:
            out.append(grp[int(i)])
    rng.shuffle(out)
    return out[:max_n]


def run_seed_worker(
    seed: int,
    data_dir_str: str,
    max_train: int,
    max_test: int,
    precision_mode: str,
    ram_floor_gb: float,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t_seed = time.time()
    check_ram_floor(ram_floor_gb)

    data_dir = Path(data_dir_str)
    train_all = load_shd_split(data_dir / "shd_train.h5.gz")
    test_all = load_shd_split(data_dir / "shd_test.h5.gz")
    tr_full, _ = make_speaker_val_split(train_all)

    rng = np.random.default_rng(seed)
    tr_sub = stratified_subsample(tr_full, max_train, rng)
    te_sub = stratified_subsample(test_all, max_test, rng)
    train_speakers = set(int(s.speaker) for s in tr_sub)

    x_tr = [bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700)[0] for s in tr_sub]
    x_te = [bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700)[0] for s in te_sub]
    y_tr = np.array([int(s.label) for s in tr_sub], dtype=np.int64)
    y_te = np.array([int(s.label) for s in te_sub], dtype=np.int64)
    unseen_mask = np.array([not (int(s.speaker) in train_speakers) for s in te_sub], dtype=bool)
    seen_mask = ~unseen_mask

    seed_out: Dict[str, Any] = {"seed": seed, "n_train": len(tr_sub), "n_test": len(te_sub), "ais_modes": {}}

    for ais_mode in ("minimal_na", "adex"):
        seed_out["ais_modes"][ais_mode] = {}
        for cond_name, kw in CONDITIONS:
            check_ram_floor(ram_floor_gb)
            t0 = time.time()
            cfg = Phase6SHDConfig(
                name=f"{ais_mode}_{cond_name}_s{seed}",
                ais_mode=ais_mode,  # type: ignore[arg-type]
                precision_mode=precision_mode,
                **kw,
            )
            net = Phase6SHDNetwork(cfg, seed=seed)

            # 1 online epoch
            for xb, y in zip(x_tr, y_tr):
                net.run_trial(xb, label=int(y), learn=True, capture_stages=False)

            # Train eval for stage probes
            tr_stages_list = []
            for xb, y in zip(x_tr, y_tr):
                out = net.run_trial(xb, label=int(y), learn=False, capture_stages=True)
                tr_stages_list.append(out["stages"])

            # Test eval
            te_stages_list = []
            preds = np.zeros(len(y_te), dtype=np.int64)
            spk_counts = np.zeros(len(y_te), dtype=np.float64)
            silent_flags = np.zeros(len(y_te), dtype=np.float64)
            out_win_spk = np.zeros((len(y_te), 4), dtype=np.float64)
            norm_l2 = np.zeros(len(y_te), dtype=np.float64)

            for i, (xb, y) in enumerate(zip(x_te, y_te)):
                out = net.run_trial(xb, label=int(y), learn=False, capture_stages=True)
                preds[i] = int(out["pred"])
                spk_counts[i] = float(out["total_spikes"])
                silent_flags[i] = 1.0 if out["silent_trial"] else 0.0
                st = out["stages"]
                te_stages_list.append(st)
                s7w = st["stage7_output_spike_timing"][: 4 * net.N].reshape(4, net.N)
                out_win_spk[i] = s7w.sum(axis=1)
                norm_l2[i] = float(np.linalg.norm(net._normalize_features(st["stage8a_readout_features"], update_ema=False)))

            tr_sd = {k: np.stack([d[k] for d in tr_stages_list], axis=0) for k in tr_stages_list[0].keys()}
            te_sd = {k: np.stack([d[k] for d in te_stages_list], axis=0) for k in te_stages_list[0].keys()}
            online_acc = float((preds == y_te).mean())
            seen_acc = float((preds[seen_mask] == y_te[seen_mask]).mean()) if seen_mask.any() else None
            unseen_acc = float((preds[unseen_mask] == y_te[unseen_mask]).mean()) if unseen_mask.any() else None
            st_res = evaluate_stage_tracing(tr_sd, y_tr, te_sd, y_te, online_acc, num_classes=20)
            sa = st_res["stage_accuracy"]
            bn = st_res["bottlenecks"]

            rec = {
                "accounting": net.accounting().to_dict(),
                "online_test_acc": online_acc,
                "seen_speaker_acc": seen_acc,
                "unseen_speaker_acc": unseen_acc,
                "silent_trial_rate": float(silent_flags.mean()),
                "mean_output_spikes": float(spk_counts.mean()),
                "mean_out_spikes_by_window": [float(out_win_spk[:, w].mean()) for w in range(4)],
                "seen_norm_l2": float(norm_l2[seen_mask].mean()) if seen_mask.any() else None,
                "unseen_norm_l2": float(norm_l2[unseen_mask].mean()) if unseen_mask.any() else None,
                "stage_accuracy": sa,
                "bottlenecks": bn,
                "s8b_minus_s9_gap": float(sa["stage8b_readout_logits"] - sa["stage9_online_output"]),
                "elapsed_s": round(time.time() - t0, 2),
            }
            seed_out["ais_modes"][ais_mode][cond_name] = rec
            print(
                f"  [seed={seed}] {ais_mode:10s} {cond_name:24s} ({rec['elapsed_s']:5.1f}s): "
                f"S9={online_acc:.4f} S8a={sa['stage8a_readout_features']:.4f} S8b={sa['stage8b_readout_logits']:.4f} "
                f"S6={sa['stage6_output_spike_count']:.4f} S7={sa['stage7_output_spike_timing']:.4f} "
                f"silent={rec['silent_trial_rate']:.2f} spk={rec['mean_output_spikes']:.1f} "
                f"d->ais={bn['dend_to_ais']:+.3f}",
                flush=True,
            )

    seed_out["total_elapsed_s"] = round(time.time() - t_seed, 2)
    return seed_out


def summarize_paired(per_seed_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    ref_names = [name for name, _ in CONDITIONS if name != "Baseline"]
    for ais_mode in ("minimal_na", "adex"):
        mode_sum: Dict[str, Any] = {"conditions": {}, "paired_contrasts_vs_baseline": {}}
        for cname, _ in CONDITIONS:
            recs = [s["ais_modes"][ais_mode][cname] for s in per_seed_list]
            mode_sum["conditions"][cname] = {
                "n_seeds": len(recs),
                "stored_trainable_params": recs[0]["accounting"]["stored_trainable_params"],
                "readout_trainable_params": recs[0]["accounting"]["readout_trainable_params"],
                "mean_online_test_acc": float(np.mean([r["online_test_acc"] for r in recs])),
                "mean_unseen_speaker_acc": float(np.mean([r["unseen_speaker_acc"] for r in recs if r["unseen_speaker_acc"] is not None])),
                "mean_silent_trial_rate": float(np.mean([r["silent_trial_rate"] for r in recs])),
                "mean_output_spikes": float(np.mean([r["mean_output_spikes"] for r in recs])),
                "mean_out_spikes_by_window": [float(np.mean([r["mean_out_spikes_by_window"][w] for r in recs])) for w in range(4)],
                "mean_s6_spk_count_acc": float(np.mean([r["stage_accuracy"]["stage6_output_spike_count"] for r in recs])),
                "mean_s7_spk_timing_acc": float(np.mean([r["stage_accuracy"]["stage7_output_spike_timing"] for r in recs])),
                "mean_s8a_acc": float(np.mean([r["stage_accuracy"]["stage8a_readout_features"] for r in recs])),
                "mean_s8b_acc": float(np.mean([r["stage_accuracy"]["stage8b_readout_logits"] for r in recs])),
                "mean_s8b_minus_s9_gap": float(np.mean([r["s8b_minus_s9_gap"] for r in recs])),
                "mean_dend_to_ais_loss": float(np.mean([r["bottlenecks"]["dend_to_ais"] for r in recs])),
            }

        # Paired stats + Holm-Bonferroni across R1..R4 vs Baseline
        p_raw_acc = []
        p_raw_sil = []
        p_raw_s7 = []
        raw_entries = {}
        for rname in ref_names:
            b_recs = [s["ais_modes"][ais_mode]["Baseline"] for s in per_seed_list]
            r_recs = [s["ais_modes"][ais_mode][rname] for s in per_seed_list]
            d_acc = [r["online_test_acc"] - b["online_test_acc"] for b, r in zip(b_recs, r_recs)]
            d_sil = [r["silent_trial_rate"] - b["silent_trial_rate"] for b, r in zip(b_recs, r_recs)]
            d_spk = [r["mean_output_spikes"] - b["mean_output_spikes"] for b, r in zip(b_recs, r_recs)]
            d_s7 = [r["stage_accuracy"]["stage7_output_spike_timing"] - b["stage_accuracy"]["stage7_output_spike_timing"] for b, r in zip(b_recs, r_recs)]
            d_gap = [r["s8b_minus_s9_gap"] - b["s8b_minus_s9_gap"] for b, r in zip(b_recs, r_recs)]
            t_acc, p_acc = paired_t_pvalue(d_acc)
            t_sil, p_sil = paired_t_pvalue(d_sil)
            t_s7, p_s7 = paired_t_pvalue(d_s7)
            p_raw_acc.append(p_acc)
            p_raw_sil.append(p_sil)
            p_raw_s7.append(p_s7)
            raw_entries[rname] = {
                "mean_diff_online_acc": float(np.mean(d_acc)),
                "per_seed_diff_online_acc": d_acc,
                "t_acc": t_acc,
                "p_raw_acc": p_acc,
                "mean_diff_silent_rate": float(np.mean(d_sil)),
                "t_sil": t_sil,
                "p_raw_sil": p_sil,
                "mean_diff_output_spikes": float(np.mean(d_spk)),
                "mean_diff_s7_timing_acc": float(np.mean(d_s7)),
                "t_s7": t_s7,
                "p_raw_s7": p_s7,
                "mean_diff_s8b_minus_s9_gap": float(np.mean(d_gap)),
            }

        p_holm_acc = holm_bonferroni(p_raw_acc)
        p_holm_sil = holm_bonferroni(p_raw_sil)
        p_holm_s7 = holm_bonferroni(p_raw_s7)
        for idx, rname in enumerate(ref_names):
            raw_entries[rname]["p_holm_acc"] = p_holm_acc[idx]
            raw_entries[rname]["p_holm_sil"] = p_holm_sil[idx]
            raw_entries[rname]["p_holm_s7"] = p_holm_s7[idx]
            mode_sum["paired_contrasts_vs_baseline"][rname] = raw_entries[rname]

        summary[ais_mode] = mode_sum
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--marker-file", default="")
    p.add_argument("--seeds", default="61012,61013,61014")
    p.add_argument("--max-train", type=int, default=120)
    p.add_argument("--max-test", type=int, default=60)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--precision", default="cpu_float64")
    p.add_argument("--ram-floor-gb", type=float, default=1.5)
    args = p.parse_args()

    seeds = [validate_phase6_seed(int(s.strip())) for s in args.seeds.split(",") if s.strip()]
    avail = check_ram_floor(args.ram_floor_gb)
    print(
        f"[Phase 6 Refinements] seeds={seeds} max_tr={args.max_train} max_te={args.max_test} "
        f"workers={args.workers} precision={args.precision} avail_ram={avail:.2f}GB",
        flush=True,
    )

    t0 = time.time()
    per_seed_results: List[Dict[str, Any]] = []
    n_workers = min(args.workers, len(seeds))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {
            ex.submit(
                run_seed_worker,
                s,
                args.data_dir,
                args.max_train,
                args.max_test,
                args.precision,
                args.ram_floor_gb,
            ): s
            for s in seeds
        }
        for fut in as_completed(futs):
            res = fut.result()
            per_seed_results.append(res)
            print(f"[Phase 6 Refinements] Completed seed {res['seed']} in {res['total_elapsed_s']}s", flush=True)

    per_seed_results.sort(key=lambda d: d["seed"])
    out_obj = {
        "phase": "v0.8.0-phase6-shd-refinements",
        "seeds": seeds,
        "n_train": args.max_train,
        "n_test": args.max_test,
        "precision_mode": args.precision,
        "total_wall_s": round(time.time() - t0, 2),
        "summary": summarize_paired(per_seed_results),
        "per_seed": per_seed_results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[Phase 6 Refinements] Wrote {out_path} (wall={out_obj['total_wall_s']}s)", flush=True)
    if args.marker_file:
        mp = Path(args.marker_file)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(f"DONE {out_obj['total_wall_s']}s" + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
