"""Worker for Phase 6 SHD v2 Powered Head-to-Head + Preregistered Refinements (CPU float64)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
torch.set_num_threads(4)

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


def build_arms(mode: str) -> List[Phase6SHDV2Config]:
    anchor = Phase6SHDV2Config(
        name="Anchor_Step4_NMDA_DivNorm_Eprop",
        ais_mode="adex",
        recurrence_pv_enabled=True,
        nmda_enabled=True,
        g_bar_nmda_total_nS=10.0,
        tau_nmda_decay_ms=65.0,
        input_divisive_norm=True,
        credit_mode="eprop_symmetric",
        eta_syn=0.03,
        lr_readout=0.02,
    )
    if mode == "h2h_only":
        return [anchor]

    ref_a = Phase6SHDV2Config(
        name="RefA_AuditorySTD_Eprop",
        ais_mode="adex",
        recurrence_pv_enabled=True,
        nmda_enabled=True,
        g_bar_nmda_total_nS=10.0,
        tau_nmda_decay_ms=65.0,
        input_divisive_norm=True,
        stp_enabled=True,
        stp_u_baseline=0.50,
        stp_tau_d_ms=450.0,
        stp_tau_f_ms=20.0,
        credit_mode="eprop_symmetric",
        eta_syn=0.03,
        lr_readout=0.02,
    )
    ref_b = Phase6SHDV2Config(
        name="RefB_SoftBounds_Homeostasis_Eprop",
        ais_mode="adex",
        recurrence_pv_enabled=True,
        nmda_enabled=True,
        g_bar_nmda_total_nS=10.0,
        tau_nmda_decay_ms=65.0,
        input_divisive_norm=True,
        soft_weight_bounds=True,
        homeostatic_scaling_enabled=True,
        homeostatic_target_spikes_per_neuron=1.0,
        homeostatic_rate=0.01,
        credit_mode="eprop_symmetric",
        eta_syn=0.03,
        lr_readout=0.02,
    )
    ref_ab = Phase6SHDV2Config(
        name="RefAB_Combined_Eprop",
        ais_mode="adex",
        recurrence_pv_enabled=True,
        nmda_enabled=True,
        g_bar_nmda_total_nS=10.0,
        tau_nmda_decay_ms=65.0,
        input_divisive_norm=True,
        stp_enabled=True,
        stp_u_baseline=0.50,
        stp_tau_d_ms=450.0,
        stp_tau_f_ms=20.0,
        soft_weight_bounds=True,
        homeostatic_scaling_enabled=True,
        homeostatic_target_spikes_per_neuron=1.0,
        homeostatic_rate=0.01,
        credit_mode="eprop_symmetric",
        eta_syn=0.03,
        lr_readout=0.02,
    )
    ref_ab_frozen = Phase6SHDV2Config(
        name="RefAB_Combined_Frozen",
        ais_mode="adex",
        recurrence_pv_enabled=True,
        nmda_enabled=True,
        g_bar_nmda_total_nS=10.0,
        tau_nmda_decay_ms=65.0,
        input_divisive_norm=True,
        stp_enabled=True,
        stp_u_baseline=0.50,
        stp_tau_d_ms=450.0,
        stp_tau_f_ms=20.0,
        soft_weight_bounds=True,
        homeostatic_scaling_enabled=True,
        homeostatic_target_spikes_per_neuron=1.0,
        homeostatic_rate=0.01,
        credit_mode="frozen",
        eta_syn=0.0,
        lr_readout=0.02,
    )
    return [anchor, ref_a, ref_b, ref_ab, ref_ab_frozen]


def run_seed(seed: int, mode: str, shd_dir: Path, work_dir: Path) -> None:
    n_train, n_test, epochs, batch_size = 600, 600, 12, 32
    tr_path, te_path = find_shd_files(shd_dir)
    out_json = work_dir / f"V0_8_0_PHASE6_SHD_V2_REF_SEED_{seed}.json"
    ckpt_json = work_dir / f"V0_8_0_PHASE6_SHD_V2_REF_SEED_{seed}.ckpt.json"
    done_marker = work_dir / f"V0_8_0_PHASE6_SHD_V2_REF_SEED_{seed}.DONE"

    if done_marker.exists() and out_json.exists():
        print(f"[SEED {seed}] Already DONE, skipping.", flush=True)
        return

    t0_all = time.time()
    print(f"=== REFINEMENT WORKER SEED {seed} (mode={mode}, threads=4, n_train={n_train}, n_test={n_test}, epochs={epochs}) ===", flush=True)
    tr_s = load_shd_split(tr_path, max_samples=n_train, seed=seed)
    te_s = load_shd_split(te_path, max_samples=n_test, seed=seed)

    Xtr = np.stack([bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0] for s in tr_s], axis=0).astype(np.uint8)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0] for s in te_s], axis=0).astype(np.uint8)
    ytr = np.array([s.label for s in tr_s], dtype=np.int64)
    yte = np.array([s.label for s in te_s], dtype=np.int64)
    tr_spk = np.array([s.speaker for s in tr_s], dtype=np.int64)
    te_spk = np.array([s.speaker for s in te_s], dtype=np.int64)

    rec: Dict[str, Any] = {"mode": mode, "uan_v2": {}, "baselines": {}}
    if ckpt_json.exists():
        try:
            rec = json.loads(ckpt_json.read_text(encoding="utf-8")).get("record", rec)
        except Exception:
            pass

    arms = build_arms(mode)
    for cfg in arms:
        if cfg.name in rec["uan_v2"]:
            print(f"  [{seed}] {cfg.name}: loaded from ckpt (acc={rec['uan_v2'][cfg.name]['test_acc']:.4f})", flush=True)
            continue
        t0 = time.time()
        r = train_eval_shd_v2(
            cfg, seed=seed, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte,
            test_speakers=te_spk, train_speakers=tr_spk, epochs=epochs, batch_size=batch_size,
        )
        r["wall_s"] = round(time.time() - t0, 2)
        rec["uan_v2"][cfg.name] = r
        ckpt_json.write_text(json.dumps({"seed": seed, "mode": mode, "record": rec}, indent=2), encoding="utf-8")
        print(
            f"  [{seed}] {cfg.name}: acc={r['test_acc']:.4f}, zero_spk={r['test_acc_spikes_zeroed']:.4f}, "
            f"unseen={r['unseen_speaker_acc']:.4f}, xlang={r['cross_language_error_frac']:.3f}, "
            f"spk={r['mean_output_spikes']:.1f}, sil={r['silent_trial_rate']:.3f}, "
            f"|dw|={r['w_in_mean_abs_dw']:.4f}, max_dw={r['w_in_max_abs_dw']:.3f}, oob={r['oob_events']}, wall={r['wall_s']}s",
            flush=True,
        )

    # Parameter-matched baselines (exact verified signatures)
    target_params = rec["uan_v2"]["Anchor_Step4_NMDA_DivNorm_Eprop"]["accounting"]["stored_trainable_params"]
    Xtr_f = Xtr.astype(np.float64)
    Xte_f = Xte.astype(np.float64)
    Xtr_seq = downsample_binned_for_seq_baseline(Xtr_f, seq_len=50, freq_dim=70)
    Xte_seq = downsample_binned_for_seq_baseline(Xte_f, seq_len=50, freq_dim=70)

    lin_cnt = fit_eval_linear_count_baseline(Xtr_f, ytr, Xte_f, yte, num_classes=20)
    lin_tim = fit_eval_linear_timing_baseline(Xtr_f, ytr, Xte_f, yte, num_classes=20, num_time_bins=5)
    lstm_m = build_param_matched_lstm(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
    lstm_res = train_eval_torch_baseline(lstm_m, Xtr_seq, ytr, Xte_seq, yte, epochs=epochs, batch_size=batch_size, seed=seed)
    trf_m = build_param_matched_transformer(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
    trf_res = train_eval_torch_baseline(trf_m, Xtr_seq, ytr, Xte_seq, yte, epochs=epochs, batch_size=batch_size, seed=seed)

    rec["baselines"] = {
        "Linear_Count": lin_cnt,
        "Linear_Timing": lin_tim,
        "LSTM_ParamMatched": lstm_res,
        "Transformer_ParamMatched": trf_res,
    }
    print(
        f"  [{seed}] Baselines: LinCnt={lin_cnt['test_acc']:.4f}, LinTim={lin_tim['test_acc']:.4f}, "
        f"LSTM={lstm_res['test_acc']:.4f}, Transf={trf_res['test_acc']:.4f}",
        flush=True,
    )

    out_json.write_text(json.dumps({"seed": seed, "mode": mode, "record": rec}, indent=2), encoding="utf-8")
    done_marker.write_text(
        f"DONE seed={seed} mode={mode} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} wall={time.time()-t0_all:.1f}s\n",
        encoding="utf-8",
    )
    print(f"=== SEED {seed} COMPLETE ({time.time()-t0_all:.1f}s) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True, help="Comma-separated seed:mode pairs, e.g. 62004:full,62007:h2h_only")
    args = parser.parse_args()
    shd_dir = REPO.parent / "datasets" / "shd"
    work_dir = REPO.parent / "_phase6_shd_v2"
    work_dir.mkdir(parents=True, exist_ok=True)
    for item in args.jobs.split(","):
        s_str, mode = item.strip().split(":")
        run_seed(int(s_str), mode.strip(), shd_dir, work_dir)


if __name__ == "__main__":
    main()
