"""Single-seed worker for Phase 6 SHD v2 benchmark (exact parity with run_v080_phase6_shd_v2_benchmark.py)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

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
from unified_neuron_synapse.experimental.phase6_shd_v2 import Phase6SHDV2Config, train_eval_shd_v2


def find_shd_files(shd_dir: Path) -> tuple[Path, Path]:
    tr = next(shd_dir / f for f in ("shd_train.h5", "shd_train.h5.gz", "shd_train.npz") if (shd_dir / f).exists())
    te = next(shd_dir / f for f in ("shd_test.h5", "shd_test.h5.gz", "shd_test.npz") if (shd_dir / f).exists())
    return tr, te


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(int(args.threads))
    seed = int(args.seed)

    t_start = time.time()
    shd_dir = REPO.parent / "datasets" / "shd"
    work_dir = REPO.parent / "_phase6_shd_v2"
    work_dir.mkdir(parents=True, exist_ok=True)

    out_json = work_dir / f"V0_8_0_PHASE6_SHD_V2_SEED_{seed}.json"
    ckpt_json = work_dir / f"V0_8_0_PHASE6_SHD_V2_SEED_{seed}.ckpt.json"
    marker = work_dir / f"V0_8_0_PHASE6_SHD_V2_SEED_{seed}.DONE"

    n_train = 600
    n_test = 600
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

    print(f"=== WORKER SEED {seed} (threads={args.threads}, n_train={n_train}, n_test={n_test}, epochs={epochs}) ===", flush=True)
    tr_s = load_shd_split(tr_path, max_samples=n_train, seed=seed)
    te_s = load_shd_split(te_path, max_samples=n_test, seed=seed)
    Xtr = np.stack([np.clip(bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0], 0, 255).astype(np.uint8) for s in tr_s], axis=0)
    Xte = np.stack([np.clip(bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0], 0, 255).astype(np.uint8) for s in te_s], axis=0)
    ytr = np.array([s.label for s in tr_s], dtype=np.int64)
    yte = np.array([s.label for s in te_s], dtype=np.int64)
    spk_tr = np.array([s.speaker for s in tr_s], dtype=np.int64)
    spk_te = np.array([s.speaker for s in te_s], dtype=np.int64)

    seed_rec: Dict[str, Any] = {"uan_v2": {}, "baselines": {}}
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
        with open(ckpt_json, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "record": seed_rec}, f, indent=2)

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
    wall = round(time.time() - t_start, 2)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "wall_s": wall, "record": seed_rec}, f, indent=2)
    with open(marker, "w", encoding="utf-8") as f:
        f.write(f"DONE seed={seed} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} wall={wall}s\n")
    print(f"WORKER_SEED_{seed}_DONE wall={wall}s", flush=True)


if __name__ == "__main__":
    main()
