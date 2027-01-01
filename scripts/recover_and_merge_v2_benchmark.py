"""Recover baselines from saved UAN v2 checkpoints without rerunning any completed UAN arm."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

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
    load_shd_split,
    train_eval_torch_baseline,
)

EXPECTED_ARMS = [
    "Step2_AdEx_SpikeOnly_Frozen",
    "Step3_AdEx_SpikeOnly_Eprop",
    "Step4_AdEx_RecPV_Frozen",
    "Step4_AdEx_RecPV_Eprop",
    "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop",
]


def find_shd_files(shd_dir: Path) -> tuple[Path, Path]:
    tr = next(shd_dir / f for f in ("shd_train.h5", "shd_train.h5.gz", "shd_train.npz") if (shd_dir / f).exists())
    te = next(shd_dir / f for f in ("shd_test.h5", "shd_test.h5.gz", "shd_test.npz") if (shd_dir / f).exists())
    return tr, te


def compute_baselines_for_seed(seed: int, target_params: int, tr_path: Path, te_path: Path) -> Dict[str, Any]:
    n_train, n_test, epochs, batch_size = 600, 600, 12, 32
    tr_s = load_shd_split(tr_path, max_samples=n_train, seed=seed)
    te_s = load_shd_split(te_path, max_samples=n_test, seed=seed)
    Xtr = np.stack([bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0] for s in tr_s], axis=0)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0] for s in te_s], axis=0)
    ytr = np.array([s.label for s in tr_s], dtype=np.int64)
    yte = np.array([s.label for s in te_s], dtype=np.int64)

    Xtr_seq = downsample_binned_for_seq_baseline(Xtr, seq_len=50, freq_dim=70)
    Xte_seq = downsample_binned_for_seq_baseline(Xte, seq_len=50, freq_dim=70)

    lin_cnt = fit_eval_linear_count_baseline(Xtr, ytr, Xte, yte, num_classes=20)
    lin_tim = fit_eval_linear_timing_baseline(Xtr, ytr, Xte, yte, num_classes=20, num_time_bins=5)
    lstm_m = build_param_matched_lstm(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
    lstm_res = train_eval_torch_baseline(lstm_m, Xtr_seq, ytr, Xte_seq, yte, epochs=epochs, batch_size=batch_size, seed=seed)
    trf_m = build_param_matched_transformer(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
    trf_res = train_eval_torch_baseline(trf_m, Xtr_seq, ytr, Xte_seq, yte, epochs=epochs, batch_size=batch_size, seed=seed)
    return {
        "Linear_Count": lin_cnt,
        "Linear_Timing": lin_tim,
        "LSTM_ParamMatched": lstm_res,
        "Transformer_ParamMatched": trf_res,
    }


def main() -> None:
    shd_dir = REPO.parent / "datasets" / "shd"
    work_dir = REPO.parent / "_phase6_shd_v2"
    tr_path, te_path = find_shd_files(shd_dir)

    seed_sources = {
        62001: (work_dir / "V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.ckpt.json", "nested"),
        62002: (work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62002.ckpt.json", "flat"),
        62003: (work_dir / "V0_8_0_PHASE6_SHD_V2_SEED_62003.ckpt.json", "flat"),
    }

    done_seeds = set()
    print("[RECOVER] Starting baseline recovery for seeds 62001, 62002, 62003...", flush=True)
    while len(done_seeds) < 3:
        for seed, (ckpt_path, kind) in seed_sources.items():
            if seed in done_seeds:
                continue
            out_json = work_dir / f"V0_8_0_PHASE6_SHD_V2_SEED_{seed}.json"
            done_marker = work_dir / f"V0_8_0_PHASE6_SHD_V2_SEED_{seed}.DONE"
            if done_marker.exists() and out_json.exists():
                done_seeds.add(seed)
                continue
            if not ckpt_path.exists():
                continue
            try:
                raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
                rec = raw.get("seeds_done_partial", {}).get(str(seed), {}) if kind == "nested" else raw.get("record", {})
                uan = rec.get("uan_v2", {})
                if all(a in uan for a in EXPECTED_ARMS):
                    t0 = time.time()
                    target_params = uan["Step4_AdEx_RecPV_Eprop"]["accounting"]["stored_trainable_params"]
                    print(f"[RECOVER] Seed {seed}: all 5 UAN arms present! Computing baselines (target_params={target_params})...", flush=True)
                    baselines = compute_baselines_for_seed(seed, target_params, tr_path, te_path)
                    rec["baselines"] = baselines
                    out_json.write_text(json.dumps({"seed": seed, "recovered_baselines": True, "record": rec}, indent=2), encoding="utf-8")
                    done_marker.write_text(
                        f"DONE seed={seed} recovered_baselines {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} wall={time.time()-t0:.1f}s\n",
                        encoding="utf-8",
                    )
                    print(
                        f"[RECOVER] Seed {seed} DONE ({time.time()-t0:.1f}s): "
                        f"LinCnt={baselines['Linear_Count']['test_acc']:.4f}, LinTim={baselines['Linear_Timing']['test_acc']:.4f}, "
                        f"LSTM={baselines['LSTM_ParamMatched']['test_acc']:.4f}, Transf={baselines['Transformer_ParamMatched']['test_acc']:.4f}",
                        flush=True,
                    )
                    done_seeds.add(seed)
            except Exception as e:
                print(f"[RECOVER] Transient warning on seed {seed}: {e}", flush=True)
        if len(done_seeds) < 3:
            time.sleep(15)

    print("[RECOVER] All 3 seeds recovered! Merger PID 22548 will now write final JSON and .DONE marker.", flush=True)


if __name__ == "__main__":
    main()
