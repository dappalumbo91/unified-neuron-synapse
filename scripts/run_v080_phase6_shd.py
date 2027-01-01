"""v0.8.0 Phase 6 (Stage 1) — SHD Real-Speech Proof-of-Concept Runner.

Opt-in experimental runner for Spiking Heidelberg Digits (SHD).
Does not modify any v0.7.2 or Phase 5 defaults, gates, thresholds, or locked seeds 901-910.

Features:
- Verifies SHD published MD5 checksums before loading.
- Enforces RAM guard (waits cleanly while free system RAM < --ram-floor-gb, default 1.5 GB).
- Respects PrecisionPolicy (cuda_float64 or cpu_float64; never pure float32 online learning).
- Runs UAN (minimal_na and/or adex AIS), 9-stage train-only Ridge attribution,
  seen-vs-unseen speaker three-decoder shift analysis, Holm-Bonferroni seed summary,
  and parameter-matched baselines (Linear Count, Linear Binned Timing, LSTM, Transformer).
- Supports --mode smoke (fast subset) and --mode dev (development cohort on fresh seeds 61001+).
- Writes JSON results and a completion marker file.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unified_neuron_synapse.experimental.phase6_shd import (
    SHD_DEFAULT_VAL_SPEAKERS,
    SHD_NUM_CHANNELS,
    SHD_NUM_CLASSES,
    SHD_UNSEEN_TEST_SPEAKERS,
    Phase6SHDConfig,
    Phase6SHDNetwork,
    SHDSample,
    bin_shd_spikes,
    build_param_matched_lstm,
    build_param_matched_transformer,
    compute_file_hashes,
    downsample_binned_for_seq_baseline,
    evaluate_stage_tracing,
    evaluate_three_decoder_shift,
    fit_eval_linear_count_baseline,
    fit_eval_linear_timing_baseline,
    holm_bonferroni,
    load_shd_split,
    make_speaker_val_split,
    paired_t_pvalue,
    train_eval_torch_baseline,
    validate_phase6_seed,
    verify_shd_md5,
)


def free_ram_gb() -> float:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / (1024.0 ** 3)
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 ** 2)
    except OSError:
        pass
    return 8.0


def wait_for_ram(floor_gb: float, max_wait_s: float = 600.0) -> float:
    t0 = time.time()
    while True:
        avail = free_ram_gb()
        if avail >= floor_gb or (time.time() - t0) >= max_wait_s:
            return avail
        print(f"[RAM guard] free={avail:.2f} GB < floor={floor_gb:.2f} GB; waiting 15s...", flush=True)
        gc.collect()
        time.sleep(15.0)


def resolve_precision_mode(requested: str, min_free_vram_mb: float = 500.0) -> str:
    if requested == "cpu_float64":
        return "cpu_float64"
    if requested in ("cuda_float64", "auto"):
        if torch.cuda.is_available():
            try:
                free_b, _ = torch.cuda.mem_get_info()
                free_mb = free_b / (1024.0 ** 2)
                if free_mb >= min_free_vram_mb:
                    return "cuda_float64"
                print(
                    f"[GPU guard] free VRAM={free_mb:.0f} MB < {min_free_vram_mb:.0f} MB; "
                    "falling back to cpu_float64 without touching other GPU processes.",
                    flush=True,
                )
            except Exception:
                return "cuda_float64"
        if requested == "cuda_float64":
            raise RuntimeError("cuda_float64 requested but insufficient free VRAM or no CUDA device.")
    return "cpu_float64"


def _bin_split(
    samples: Sequence[SHDSample],
    cfg: Phase6SHDConfig,
    seed: int,
) -> tuple[List[np.ndarray], np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(int(seed) + 10000) if cfg.shuffle_input_times else None
    xs: List[np.ndarray] = []
    ys: List[int] = []
    spks: List[int] = []
    tot_col = 0
    for s in samples:
        b, col = bin_shd_spikes(
            s,
            duration_ms=cfg.duration_ms,
            dt_ms=cfg.dt_ms,
            num_channels=cfg.num_input_channels,
            raw_channels=cfg.raw_input_channels,
            shuffle_times_rng=rng,
        )
        xs.append(b)
        ys.append(s.label)
        spks.append(s.speaker)
        tot_col += col
    return xs, np.asarray(ys, dtype=np.int64), np.asarray(spks, dtype=np.int64), tot_col


def run_single_seed(
    seed: int,
    train_samples: Sequence[SHDSample],
    val_samples: Sequence[SHDSample],
    test_samples: Sequence[SHDSample],
    cfg: Phase6SHDConfig,
    epochs: int = 1,
    baseline_epochs: int = 15,
    ram_floor_gb: float = 1.5,
) -> Dict[str, Any]:
    validate_phase6_seed(seed)
    wait_for_ram(ram_floor_gb)
    t0 = time.time()

    Xtr, ytr, spk_tr, col_tr = _bin_split(train_samples, cfg, seed)
    Xva, yva, spk_va, _ = _bin_split(val_samples, cfg, seed + 1)
    Xte, yte, spk_te, col_te = _bin_split(test_samples, cfg, seed + 2)

    net = Phase6SHDNetwork(cfg, seed=seed)
    acct = net.accounting().to_dict()
    rng = np.random.default_rng(int(seed) + 20000)

    # Online training epochs
    train_correct = 0
    train_total = 0
    for _ep in range(int(epochs)):
        order = rng.permutation(len(Xtr))
        for idx in order:
            res = net.run_trial(Xtr[int(idx)], label=int(ytr[int(idx)]), learn=True, capture_stages=False)
            train_correct += int(res["pred"] == int(ytr[int(idx)]))
            train_total += 1

    # Capture stage features strictly with learn=False (zero weight mutation)
    def _eval_capture(xs: Sequence[np.ndarray], ys: np.ndarray) -> tuple[float, float, float, Dict[str, np.ndarray]]:
        stage_lists: Dict[str, List[np.ndarray]] = {}
        preds = []
        tot_spks = []
        silents = []
        for x, y in zip(xs, ys):
            r = net.run_trial(x, label=int(y), learn=False, capture_stages=True)
            preds.append(r["pred"])
            tot_spks.append(r["total_spikes"])
            silents.append(1.0 if r["silent_trial"] else 0.0)
            for k, v in r["stages"].items():
                stage_lists.setdefault(k, []).append(v)
        acc = float(np.mean(np.asarray(preds, dtype=np.int64) == ys)) if len(ys) else 0.0
        stages = {k: np.stack(v, axis=0) for k, v in stage_lists.items()}
        return acc, float(np.mean(tot_spks)) if tot_spks else 0.0, float(np.mean(silents)) if silents else 0.0, stages

    tr_eval_acc, tr_mean_spk, tr_silent, tr_stages = _eval_capture(Xtr, ytr)
    va_acc, va_mean_spk, va_silent, va_stages = _eval_capture(Xva, yva)
    te_acc, te_mean_spk, te_silent, te_stages = _eval_capture(Xte, yte)

    # 9-stage trace (train -> test, train -> val)
    trace_test = evaluate_stage_tracing(
        tr_stages, ytr, te_stages, yte, online_test_acc=te_acc, num_classes=cfg.num_classes
    )
    trace_val = evaluate_stage_tracing(
        tr_stages, ytr, va_stages, yva, online_test_acc=va_acc, num_classes=cfg.num_classes
    )

    # Seen-speaker vs unseen-speaker (speakers 4 & 5) breakdown + 3-decoder shift analysis
    unseen_mask = np.isin(spk_te, list(SHD_UNSEEN_TEST_SPEAKERS))
    seen_mask = ~unseen_mask
    te_preds = np.argmax(te_stages["stage8b_readout_logits"], axis=1)
    seen_online_acc = float(np.mean(te_preds[seen_mask] == yte[seen_mask])) if np.any(seen_mask) else float("nan")
    unseen_online_acc = float(np.mean(te_preds[unseen_mask] == yte[unseen_mask])) if np.any(unseen_mask) else float("nan")

    # Three-decoder comparison on speaker shift:
    # Frozen decoder trained on train speakers, evaluated on unseen test speakers under frozen vs live norm,
    # compared with refit decoder trained on speaker-independent val set (unseen during training) and online readout.
    three_dec_unseen = (
        evaluate_three_decoder_shift(
            X_pre_train=tr_stages["stage8a_readout_features"],
            y_pre_train=ytr,
            X_shift_train=va_stages["stage8a_readout_features"],
            y_shift_train=yva,
            X_shift_eval=te_stages["stage8a_readout_features"][unseen_mask],
            y_shift_eval=yte[unseen_mask],
            online_shift_eval_acc=unseen_online_acc,
            num_classes=cfg.num_classes,
        )
        if (np.any(unseen_mask) and len(yva) >= cfg.num_classes)
        else {}
    )

    # Baselines (all readout parameters explicitly counted)
    bl_count = fit_eval_linear_count_baseline(Xtr, ytr, Xte, yte, num_classes=cfg.num_classes)
    bl_timing = fit_eval_linear_timing_baseline(Xtr, ytr, Xte, yte, num_classes=cfg.num_classes)

    seq_tr = downsample_binned_for_seq_baseline(Xtr, seq_len=50, freq_dim=70)
    seq_te = downsample_binned_for_seq_baseline(Xte, seq_len=50, freq_dim=70)
    target_p = acct["stored_trainable_params"]
    seq_dev = "cuda" if cfg.precision_mode == "cuda_float64" else "cpu"

    lstm_model = build_param_matched_lstm(
        input_dim=seq_tr.shape[2], num_classes=cfg.num_classes, target_params=target_p, seed=seed
    )
    bl_lstm = train_eval_torch_baseline(
        lstm_model, seq_tr, ytr, seq_te, yte, epochs=baseline_epochs, seed=seed, device=seq_dev
    )
    bl_lstm["name"] = "Baseline_ParamMatched_LSTM"

    tf_model = build_param_matched_transformer(
        input_dim=seq_tr.shape[2], num_classes=cfg.num_classes, target_params=target_p, seed=seed
    )
    bl_tf = train_eval_torch_baseline(
        tf_model, seq_tr, ytr, seq_te, yte, epochs=baseline_epochs, seed=seed, device=seq_dev
    )
    bl_tf["name"] = "Baseline_ParamMatched_Transformer"

    elapsed_s = round(time.time() - t0, 2)
    return {
        "seed": seed,
        "config": cfg.to_dict(),
        "accounting": acct,
        "n_train": len(Xtr),
        "n_val": len(Xva),
        "n_test": len(Xte),
        "collisions_train": col_tr,
        "collisions_test": col_te,
        "online_train_pass_acc": round(train_correct / max(1, train_total), 4),
        "online_train_eval_acc": round(tr_eval_acc, 4),
        "online_val_acc": round(va_acc, 4),
        "online_test_acc": round(te_acc, 4),
        "online_test_seen_speaker_acc": round(seen_online_acc, 4) if not np.isnan(seen_online_acc) else None,
        "online_test_unseen_speaker_acc": round(unseen_online_acc, 4) if not np.isnan(unseen_online_acc) else None,
        "mean_output_spikes_test": round(te_mean_spk, 2),
        "silent_trial_rate_test": round(te_silent, 4),
        "stage_tracing_test": trace_test,
        "stage_tracing_val": trace_val,
        "three_decoder_unseen_speakers": three_dec_unseen,
        "baselines": {
            "linear_count": bl_count,
            "linear_timing": bl_timing,
            "param_matched_lstm": bl_lstm,
            "param_matched_transformer": bl_tf,
        },
        "elapsed_s": elapsed_s,
    }


def summarize_cohort(seed_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-seed metrics and run Holm-Bonferroni corrected paired tests (seed = unit)."""
    if not seed_results:
        return {}
    online_te = [r["online_test_acc"] for r in seed_results]
    s8a_te = [r["stage_tracing_test"]["stage_accuracy"]["stage8a_readout_features"] for r in seed_results]
    underuse = [a - b for a, b in zip(s8a_te, online_te)]
    dend_ais = [r["stage_tracing_test"]["bottlenecks"]["dend_to_ais"] for r in seed_results]
    bl_cnt = [r["baselines"]["linear_count"]["test_acc"] for r in seed_results]
    bl_tim = [r["baselines"]["linear_timing"]["test_acc"] for r in seed_results]
    bl_lstm = [r["baselines"]["param_matched_lstm"]["test_acc"] for r in seed_results]
    bl_tf = [r["baselines"]["param_matched_transformer"]["test_acc"] for r in seed_results]

    contrasts = {
        "readout_underuse_s8a_minus_online": underuse,
        "dend_to_ais_loss": dend_ais,
        "uan_online_minus_linear_count": [u - c for u, c in zip(online_te, bl_cnt)],
        "uan_s8a_minus_linear_count": [u - c for u, c in zip(s8a_te, bl_cnt)],
    }
    raw_means = {}
    raw_ps = []
    names = list(contrasts.keys())
    for k in names:
        m, p = paired_t_pvalue(contrasts[k])
        raw_means[k] = round(m, 4)
        raw_ps.append(p)
    adj_ps = holm_bonferroni(raw_ps)

    return {
        "n_seeds": len(seed_results),
        "seeds": [r["seed"] for r in seed_results],
        "mean_online_test_acc": round(float(np.mean(online_te)), 4),
        "mean_stage8a_test_acc": round(float(np.mean(s8a_te)), 4),
        "mean_linear_count_acc": round(float(np.mean(bl_cnt)), 4),
        "mean_linear_timing_acc": round(float(np.mean(bl_tim)), 4),
        "mean_lstm_acc": round(float(np.mean(bl_lstm)), 4),
        "mean_transformer_acc": round(float(np.mean(bl_tf)), 4),
        "holm_contrasts": {
            names[i]: {
                "mean_diff": raw_means[names[i]],
                "p_uncorrected": round(raw_ps[i], 6),
                "p_holm": round(adj_ps[i], 6),
                "supported_holm_005": bool(adj_ps[i] < 0.05 and raw_means[names[i]] > 0.0),
            }
            for i in range(len(names))
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run UAN Phase 6 SHD speech proof-of-concept.")
    ap.add_argument("--data-dir", type=Path, required=True, help="External directory containing shd_train.h5.gz and shd_test.h5.gz")
    ap.add_argument("--out-json", type=Path, required=True, help="Output JSON path")
    ap.add_argument("--marker-file", type=Path, default=None, help="Optional completion marker file")
    ap.add_argument("--mode", choices=["smoke", "dev"], default="smoke")
    ap.add_argument("--seeds", type=str, default="61001", help="Comma-separated fresh seeds (never 901-910)")
    ap.add_argument("--ais-modes", type=str, default="minimal_na", help="Comma-separated AIS modes: minimal_na,adex")
    ap.add_argument("--num-neurons", type=int, default=64)
    ap.add_argument("--num-dendrites", type=int, default=4)
    ap.add_argument("--fan-in", type=int, default=32)
    ap.add_argument("--num-channels", type=int, default=SHD_NUM_CHANNELS)
    ap.add_argument("--dt-ms", type=float, default=1.0)
    ap.add_argument("--duration-ms", type=float, default=1000.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--baseline-epochs", type=int, default=15)
    ap.add_argument("--max-train", type=int, default=None, help="Optional stratified cap on train+val samples")
    ap.add_argument("--max-test", type=int, default=None, help="Optional stratified cap on test samples")
    ap.add_argument("--precision", choices=["auto", "cuda_float64", "cpu_float64"], default="auto")
    ap.add_argument("--ram-floor-gb", type=float, default=1.5)
    ap.add_argument("--shuffle-times", action="store_true", help="Run time-shuffled spike control (H5 ablation)")
    args = ap.parse_args()

    seeds = [validate_phase6_seed(int(s.strip())) for s in args.seeds.split(",") if s.strip()]
    ais_modes = [x.strip() for x in args.ais_modes.split(",") if x.strip()]

    train_path = args.data_dir / "shd_train.h5.gz"
    test_path = args.data_dir / "shd_test.h5.gz"
    if not train_path.exists():
        train_path = args.data_dir / "shd_train.h5"
    if not test_path.exists():
        test_path = args.data_dir / "shd_test.h5"

    ok_tr, md5_tr = verify_shd_md5(train_path)
    ok_te, md5_te = verify_shd_md5(test_path)
    if not (ok_tr and ok_te):
        raise RuntimeError(f"SHD MD5 verification failed: train=({ok_tr}, {md5_tr}), test=({ok_te}, {md5_te})")

    prec_mode = resolve_precision_mode(args.precision)
    max_tr = args.max_train if args.max_train is not None else (200 if args.mode == "smoke" else 1200)
    max_te = args.max_test if args.max_test is not None else (100 if args.mode == "smoke" else 400)

    print(
        f"[Phase 6 SHD] mode={args.mode} precision={prec_mode} seeds={seeds} ais={ais_modes} "
        f"N={args.num_neurons} K={args.num_dendrites} F={args.fan_in} C={args.num_channels} "
        f"dt={args.dt_ms}ms T={args.duration_ms}ms max_tr={max_tr} max_te={max_te}",
        flush=True,
    )

    all_train = load_shd_split(train_path, max_samples=None)
    tr_full, va_full = make_speaker_val_split(all_train, val_speakers=SHD_DEFAULT_VAL_SPEAKERS)
    te_full = load_shd_split(test_path, max_samples=None)

    def _strat_cap(samples: List[SHDSample], cap: Optional[int], s: int) -> List[SHDSample]:
        if cap is None or cap >= len(samples):
            return samples
        rng = np.random.default_rng(s)
        by_c: Dict[int, List[int]] = {}
        for i, x in enumerate(samples):
            by_c.setdefault(x.label, []).append(i)
        chosen: List[int] = []
        per_c = max(1, cap // max(1, len(by_c)))
        for c in sorted(by_c.keys()):
            idxs = by_c[c]
            rng.shuffle(idxs)
            chosen.extend(idxs[:per_c])
        if len(chosen) < cap:
            rem = list(set(range(len(samples))) - set(chosen))
            rng.shuffle(rem)
            chosen.extend(rem[: cap - len(chosen)])
        chosen = chosen[:cap]
        rng.shuffle(chosen)
        return [samples[i] for i in chosen]

    conditions_out: Dict[str, Any] = {}
    for ais in ais_modes:
        cond_key = f"SHD_{ais}_N{args.num_neurons}_K{args.num_dendrites}_F{args.fan_in}_C{args.num_channels}_dt{args.dt_ms}"
        if args.shuffle_times:
            cond_key += "_timeShuffled"
        seed_runs = []
        for s in seeds:
            tr_sub = _strat_cap(tr_full, max_tr, s + 30001)
            va_sub = _strat_cap(va_full, max(40, max_tr // 5) if max_tr else None, s + 30002)
            te_sub = _strat_cap(te_full, max_te, s + 30003)
            cfg = Phase6SHDConfig(
                name=cond_key,
                num_input_channels=args.num_channels,
                raw_input_channels=SHD_NUM_CHANNELS,
                num_classes=SHD_NUM_CLASSES,
                num_neurons=args.num_neurons,
                num_dendrites=args.num_dendrites,
                fan_in_per_dendrite=args.fan_in,
                duration_ms=args.duration_ms,
                dt_ms=args.dt_ms,
                ais_mode=ais,  # type: ignore[arg-type]
                precision_mode=prec_mode,
                shuffle_input_times=bool(args.shuffle_times),
            )
            print(f"  -> Running {cond_key} seed={s} ...", flush=True)
            res = run_single_seed(
                seed=s,
                train_samples=tr_sub,
                val_samples=va_sub,
                test_samples=te_sub,
                cfg=cfg,
                epochs=args.epochs,
                baseline_epochs=args.baseline_epochs,
                ram_floor_gb=args.ram_floor_gb,
            )
            print(
                f"     done seed={s} ({res['elapsed_s']}s): online_te={res['online_test_acc']:.4f}, "
                f"S8a_te={res['stage_tracing_test']['stage_accuracy']['stage8a_readout_features']:.4f}, "
                f"lin_cnt={res['baselines']['linear_count']['test_acc']:.4f}, "
                f"lin_tim={res['baselines']['linear_timing']['test_acc']:.4f}, "
                f"lstm={res['baselines']['param_matched_lstm']['test_acc']:.4f}, "
                f"tf={res['baselines']['param_matched_transformer']['test_acc']:.4f}",
                flush=True,
            )
            seed_runs.append(res)
        conditions_out[cond_key] = {
            "summary": summarize_cohort(seed_runs),
            "per_seed": seed_runs,
        }

    payload = {
        "phase": "v0.8.0-phase6-shd-poc",
        "mode": args.mode,
        "precision_mode": prec_mode,
        "dataset": {
            "name": "Spiking Heidelberg Digits (SHD) v1.0",
            "license": "CC-BY-4.0",
            "source_url": "https://zenkelab.org/datasets/shd/",
            "train_md5": md5_tr,
            "test_md5": md5_te,
            "train_md5_verified": ok_tr,
            "test_md5_verified": ok_te,
            "total_train_samples": len(all_train),
            "total_test_samples": len(te_full),
            "val_speakers": list(SHD_DEFAULT_VAL_SPEAKERS),
        },
        "conditions": conditions_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase 6 SHD] Wrote {args.out_json}", flush=True)

    if args.marker_file is not None:
        args.marker_file.parent.mkdir(parents=True, exist_ok=True)
        args.marker_file.write_text(
            json.dumps({"status": "completed", "out_json": str(args.out_json), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
