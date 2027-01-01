#!/usr/bin/env python3
"""Phase 6 SHD Failure-Trace Diagnostic (read-only, zero mechanism changes).

Traces per-digit/language confusion, per-speaker accuracy (seen vs unseen),
minimal_na silent trials, AdEx overfiring/background firing, stage-by-stage and
per-window dend->AIS information loss, readout weight usage & shift diagnostics,
and trial-level overlap with the parameter-matched Transformer baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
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
    build_param_matched_transformer,
    downsample_binned_for_seq_baseline,
    evaluate_stage_tracing,
    evaluate_three_decoder_shift,
    fit_ridge_probe,
    eval_ridge_probe,
    load_shd_split,
    make_speaker_val_split,
    validate_phase6_seed,
)

DIGIT_NAMES = [
    "en_0", "en_1", "en_2", "en_3", "en_4", "en_5", "en_6", "en_7", "en_8", "en_9",
    "de_0", "de_1", "de_2", "de_3", "de_4", "de_5", "de_6", "de_7", "de_8", "de_9",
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


def train_and_predict_transformer(
    x_tr: List[np.ndarray],
    y_tr: np.ndarray,
    x_te: List[np.ndarray],
    y_te: np.ndarray,
    target_params: int,
    seed: int,
    epochs: int = 15,
) -> Tuple[float, np.ndarray, Dict[str, int]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr_seq = downsample_binned_for_seq_baseline(x_tr, seq_len=50, freq_dim=70)
    x_te_seq = downsample_binned_for_seq_baseline(x_te, seq_len=50, freq_dim=70)
    model = build_param_matched_transformer(input_dim=70, num_classes=20, target_params=target_params, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    xt = torch.tensor(x_tr_seq, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    xe = torch.tensor(x_te_seq, dtype=torch.float32)
    model.train()
    bs = 32
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(y_tr))
        for i in range(0, len(y_tr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            logits = model(xt[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(xe).argmax(dim=-1).numpy()
    acc = float((preds == y_te).mean())
    return acc, preds, model.param_breakdown()


def analyze_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    n = len(y_true)
    acc_total = float((y_true == y_pred).mean())
    en_mask = y_true < 10
    de_mask = y_true >= 10
    en_acc = float((y_true[en_mask] == y_pred[en_mask]).mean()) if en_mask.any() else 0.0
    de_acc = float((y_true[de_mask] == y_pred[de_mask]).mean()) if de_mask.any() else 0.0

    err_mask = y_true != y_pred
    n_err = int(err_mask.sum())
    within_lang_err = int(np.sum(err_mask & ((y_true < 10) == (y_pred < 10))))
    cross_lang_err = int(np.sum(err_mask & ((y_true < 10) != (y_pred < 10))))
    same_digit_cross_lang = int(np.sum(err_mask & ((y_true % 10) == (y_pred % 10)) & ((y_true < 10) != (y_pred < 10))))

    pair_counts = Counter()
    for yt, yp in zip(y_true[err_mask], y_pred[err_mask]):
        pair_counts[(DIGIT_NAMES[int(yt)], DIGIT_NAMES[int(yp)])] += 1
    top_confusions = [
        {"true": k[0], "pred": k[1], "count": int(v)}
        for k, v in pair_counts.most_common(12)
    ]

    per_class = {}
    for c in range(20):
        cm = y_true == c
        if cm.any():
            per_class[DIGIT_NAMES[c]] = {
                "n": int(cm.sum()),
                "correct": int((y_pred[cm] == c).sum()),
                "acc": float((y_pred[cm] == c).mean()),
            }

    return {
        "overall_acc": acc_total,
        "english_acc": en_acc,
        "german_acc": de_acc,
        "n_errors": n_err,
        "within_language_errors": within_lang_err,
        "cross_language_errors": cross_lang_err,
        "same_digit_cross_language_errors": same_digit_cross_lang,
        "within_lang_error_frac": float(within_lang_err / max(1, n_err)),
        "cross_lang_error_frac": float(cross_lang_err / max(1, n_err)),
        "top_confusions": top_confusions,
        "per_class": per_class,
    }


def analyze_speakers(y_true: np.ndarray, y_pred: np.ndarray, speakers: np.ndarray, train_speakers: set) -> Dict[str, Any]:
    out = {}
    for spk in sorted(set(int(s) for s in speakers)):
        sm = speakers == spk
        out[str(spk)] = {
            "seen_in_train": bool(spk in train_speakers),
            "n": int(sm.sum()),
            "correct": int((y_true[sm] == y_pred[sm]).sum()),
            "acc": float((y_true[sm] == y_pred[sm]).mean()),
        }
    return out


def analyze_readout_weights(net: Phase6SHDNetwork) -> Dict[str, Any]:
    # raw_feat = [win_dend_mean (W*N), win_soma_pk (W*N), win_spk (W*N)]
    W_win, N = net.W_win, net.N
    ro_W = net.ro_W  # [20, 3*W*N]
    block_size = W_win * N
    blocks = {
        "dend_mean": ro_W[:, 0:block_size],
        "soma_peak": ro_W[:, block_size : 2 * block_size],
        "spike_count": ro_W[:, 2 * block_size : 3 * block_size],
    }
    total_norm_sq = float(np.sum(ro_W ** 2)) + 1e-12
    by_block = {k: float(np.sum(v ** 2) / total_norm_sq) for k, v in blocks.items()}
    by_window = {}
    for wi in range(W_win):
        w_sq = 0.0
        for bname, bmat in blocks.items():
            seg = bmat[:, wi * N : (wi + 1) * N]
            w_sq += float(np.sum(seg ** 2))
        by_window[f"w{wi}_{wi*250}_{(wi+1)*250}ms"] = float(w_sq / total_norm_sq)
    by_block_and_window = {}
    for bname, bmat in blocks.items():
        by_block_and_window[bname] = {
            f"w{wi}": float(np.sum(bmat[:, wi * N : (wi + 1) * N] ** 2) / total_norm_sq)
            for wi in range(W_win)
        }
    return {
        "total_weight_l2": float(np.sqrt(total_norm_sq)),
        "energy_frac_by_block": by_block,
        "energy_frac_by_window": by_window,
        "energy_frac_by_block_and_window": by_block_and_window,
    }


def per_window_stage_probes(
    tr_stages: List[Dict[str, np.ndarray]],
    y_tr: np.ndarray,
    te_stages: List[Dict[str, np.ndarray]],
    y_te: np.ndarray,
    W_win: int,
    N: int,
) -> Dict[str, Dict[str, float]]:
    # S2 (W*N), S3 (W*N), S4 (W*N), S5 (W*N), S7_spk (first W*N of S7)
    res: Dict[str, Dict[str, float]] = {}
    for st in ["stage2_synapse_conductance", "stage3_dendritic_voltage", "stage4_somatic_voltage", "stage5_ais_voltage", "stage7_output_spike_timing"]:
        res[st] = {}
        X_tr = np.stack([d[st] for d in tr_stages], axis=0)
        X_te = np.stack([d[st] for d in te_stages], axis=0)
        for wi in range(W_win):
            sl = slice(wi * N, (wi + 1) * N)
            probe = fit_ridge_probe(X_tr[:, sl], y_tr, num_classes=20, lam=1.0)
            res[st][f"w{wi}_{wi*250}_{(wi+1)*250}ms"] = float(eval_ridge_probe(probe, X_te[:, sl], y_te))
    return res


def trace_ais_mode(
    ais_mode: str,
    seed: int,
    tr_samples: List[Any],
    te_samples: List[Any],
    x_tr: List[np.ndarray],
    x_te: List[np.ndarray],
    train_speakers: set,
    tf_preds: np.ndarray,
    precision_mode: str,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = Phase6SHDConfig(
        name=f"Trace_{ais_mode}_seed{seed}",
        ais_mode=ais_mode,  # type: ignore[arg-type]
        precision_mode=precision_mode,
    )
    net = Phase6SHDNetwork(cfg, seed=seed)

    # 1 online epoch (exact unmodified Phase 6 smoke protocol)
    for xb, s in zip(x_tr, tr_samples):
        net.run_trial(xb, label=int(s.label), learn=True, capture_stages=False)

    # Freeze & evaluate train (for train-only Ridge probes)
    tr_stages: List[Dict[str, np.ndarray]] = []
    tr_norm_norms: List[float] = []
    y_tr = np.array([int(s.label) for s in tr_samples], dtype=np.int64)
    for xb, s in zip(x_tr, tr_samples):
        out = net.run_trial(xb, label=int(s.label), learn=False, capture_stages=True)
        tr_stages.append(out["stages"])
        raw_f = out["stages"]["stage8a_readout_features"]
        tr_norm_norms.append(float(np.linalg.norm(net._normalize_features(raw_f, update_ema=False))))

    # Evaluate test with rich per-trial internal diagnostics
    te_stages: List[Dict[str, np.ndarray]] = []
    y_te = np.array([int(s.label) for s in te_samples], dtype=np.int64)
    spk_te = np.array([int(s.speaker) for s in te_samples], dtype=np.int64)
    preds_te = np.zeros(len(te_samples), dtype=np.int64)
    trial_records: List[Dict[str, Any]] = []

    for i, (xb, s) in enumerate(zip(x_te, te_samples)):
        out = net.run_trial(xb, label=int(s.label), learn=False, capture_stages=True)
        preds_te[i] = int(out["pred"])
        st = out["stages"]
        te_stages.append(st)

        # Input properties
        in_spk_total = float(xb.sum())
        in_active_ch = int((xb.sum(axis=0) > 0).sum())
        t_indices = np.where(xb.sum(axis=1) > 0)[0]
        in_first_ms = float(t_indices[0]) if len(t_indices) > 0 else 1000.0
        in_last_ms = float(t_indices[-1]) if len(t_indices) > 0 else 0.0
        in_win_spk = [float(xb[w * 250 : (w + 1) * 250].sum()) for w in range(4)]

        # Internal stage magnitudes
        s2 = st["stage2_synapse_conductance"].reshape(4, net.N)
        s3 = st["stage3_dendritic_voltage"].reshape(4, net.N)
        s4 = st["stage4_somatic_voltage"].reshape(4, net.N)
        s5 = st["stage5_ais_voltage"].reshape(4, net.N)
        s7_win_spk = st["stage7_output_spike_timing"][: 4 * net.N].reshape(4, net.N)
        out_win_spk = [float(s7_win_spk[w].sum()) for w in range(4)]
        raw_f = st["stage8a_readout_features"]
        norm_f = net._normalize_features(raw_f, update_ema=False)

        # Check post-speech firing (windows strictly after in_last_ms)
        post_speech_spikes = 0.0
        for w in range(4):
            if w * 250 > in_last_ms:
                post_speech_spikes += out_win_spk[w]

        trial_records.append({
            "idx": i,
            "label": int(s.label),
            "digit_name": DIGIT_NAMES[int(s.label)],
            "language": "en" if int(s.label) < 10 else "de",
            "speaker": int(s.speaker),
            "seen_speaker": bool(int(s.speaker) in train_speakers),
            "pred": int(out["pred"]),
            "correct": bool(int(out["pred"]) == int(s.label)),
            "tf_correct": bool(int(tf_preds[i]) == int(s.label)),
            "total_output_spikes": float(out["total_spikes"]),
            "silent_trial": bool(out["silent_trial"]),
            "out_spikes_by_window": out_win_spk,
            "post_speech_output_spikes": float(post_speech_spikes),
            "in_spikes_total": in_spk_total,
            "in_active_channels": in_active_ch,
            "in_first_ms": in_first_ms,
            "in_last_ms": in_last_ms,
            "in_spikes_by_window": in_win_spk,
            "max_g_ampa": float(s2.max()),
            "mean_g_ampa": float(s2.mean()),
            "max_dend_depol_mV": float(s3.max()),
            "mean_dend_depol_mV": float(s3.mean()),
            "max_soma_depol_mV": float(s4.max()),
            "max_ais_depol_mV": float(s5.max()),
            "max_ais_v_mV": float(net.e_leak + s5.max()),
            "raw_feat_l2": float(np.linalg.norm(raw_f)),
            "norm_feat_l2": float(np.linalg.norm(norm_f)),
        })

    # Silent vs firing summary (critical for minimal_na)
    silent_recs = [r for r in trial_records if r["silent_trial"]]
    firing_recs = [r for r in trial_records if not r["silent_trial"]]
    def _mean(recs, k):
        return float(np.mean([r[k] for r in recs])) if recs else None

    silent_vs_firing = {
        "n_silent": len(silent_recs),
        "n_firing": len(firing_recs),
        "silent_acc": _mean(silent_recs, "correct"),
        "firing_acc": _mean(firing_recs, "correct"),
        "silent_tf_acc": _mean(silent_recs, "tf_correct"),
        "firing_tf_acc": _mean(firing_recs, "tf_correct"),
        "silent_mean_in_spikes": _mean(silent_recs, "in_spikes_total"),
        "firing_mean_in_spikes": _mean(firing_recs, "in_spikes_total"),
        "silent_mean_in_active_ch": _mean(silent_recs, "in_active_channels"),
        "firing_mean_in_active_ch": _mean(firing_recs, "in_active_channels"),
        "silent_mean_in_last_ms": _mean(silent_recs, "in_last_ms"),
        "firing_mean_in_last_ms": _mean(firing_recs, "in_last_ms"),
        "silent_mean_max_dend_depol_mV": _mean(silent_recs, "max_dend_depol_mV"),
        "firing_mean_max_dend_depol_mV": _mean(firing_recs, "max_dend_depol_mV"),
        "silent_mean_max_soma_depol_mV": _mean(silent_recs, "max_soma_depol_mV"),
        "firing_mean_max_soma_depol_mV": _mean(firing_recs, "max_soma_depol_mV"),
        "silent_mean_max_ais_v_mV": _mean(silent_recs, "max_ais_v_mV"),
        "firing_mean_max_ais_v_mV": _mean(firing_recs, "max_ais_v_mV"),
        "silent_by_speaker": dict(Counter(str(r["speaker"]) for r in silent_recs)),
        "silent_by_language": dict(Counter(r["language"] for r in silent_recs)),
        "silent_by_digit": dict(Counter(r["digit_name"] for r in silent_recs)),
    }

    # Overfiring & temporal distribution summary (critical for AdEx)
    in_win_means = [float(np.mean([r["in_spikes_by_window"][w] for r in trial_records])) for w in range(4)]
    out_win_means = [float(np.mean([r["out_spikes_by_window"][w] for r in trial_records])) for w in range(4)]
    out_spk_arr = np.array([r["total_output_spikes"] for r in trial_records])
    post_spk_arr = np.array([r["post_speech_output_spikes"] for r in trial_records])
    firing_profile = {
        "mean_output_spikes": float(out_spk_arr.mean()),
        "median_output_spikes": float(np.median(out_spk_arr)),
        "p90_output_spikes": float(np.percentile(out_spk_arr, 90)),
        "max_output_spikes": float(out_spk_arr.max()),
        "mean_post_speech_output_spikes": float(post_spk_arr.mean()),
        "post_speech_spike_frac": float(post_spk_arr.sum() / max(1.0, out_spk_arr.sum())),
        "mean_in_spikes_by_window": in_win_means,
        "mean_out_spikes_by_window": out_win_means,
    }

    # Stage tracing + per-window stage tracing + 3-decoder unseen-speaker shift
    tr_stage_dict = {k: np.stack([d[k] for d in tr_stages], axis=0) for k in tr_stages[0].keys()}
    te_stage_dict = {k: np.stack([d[k] for d in te_stages], axis=0) for k in te_stages[0].keys()}
    stage_trace = evaluate_stage_tracing(tr_stage_dict, y_tr, te_stage_dict, y_te, float((preds_te == y_te).mean()), num_classes=20)
    win_stage_trace = per_window_stage_probes(tr_stages, y_tr, te_stages, y_te, net.W_win, net.N)

    unseen_mask = np.array([not (int(s) in train_speakers) for s in spk_te], dtype=bool)
    seen_mask = ~unseen_mask
    unseen_idx = np.where(unseen_mask)[0]
    half = max(1, len(unseen_idx) // 2)
    u_tr_idx, u_ev_idx = unseen_idx[:half], unseen_idx[half:]
    three_dec = evaluate_three_decoder_shift(
        tr_stage_dict["stage8a_readout_features"],
        y_tr,
        te_stage_dict["stage8a_readout_features"][u_tr_idx],
        y_te[u_tr_idx],
        te_stage_dict["stage8a_readout_features"][u_ev_idx],
        y_te[u_ev_idx],
        float((preds_te[u_ev_idx] == y_te[u_ev_idx]).mean()),
        num_classes=20,
    )

    # Readout normalization drift (train vs seen test vs unseen test)
    seen_norms = [trial_records[i]["norm_feat_l2"] for i in np.where(seen_mask)[0]]
    unseen_norms = [trial_records[i]["norm_feat_l2"] for i in np.where(unseen_mask)[0]]
    norm_drift = {
        "train_mean_norm_feat_l2": float(np.mean(tr_norm_norms)),
        "test_seen_mean_norm_feat_l2": float(np.mean(seen_norms)) if seen_norms else None,
        "test_unseen_mean_norm_feat_l2": float(np.mean(unseen_norms)) if unseen_norms else None,
    }

    # Transformer overlap
    both_right = [r for r in trial_records if r["correct"] and r["tf_correct"]]
    uan_only = [r for r in trial_records if r["correct"] and not r["tf_correct"]]
    tf_only = [r for r in trial_records if not r["correct"] and r["tf_correct"]]
    both_wrong = [r for r in trial_records if not r["correct"] and not r["tf_correct"]]
    tf_overlap = {
        "both_right": len(both_right),
        "uan_only": len(uan_only),
        "tf_only": len(tf_only),
        "both_wrong": len(both_wrong),
        "tf_only_silent_count": sum(1 for r in tf_only if r["silent_trial"]),
        "tf_only_mean_in_spikes": _mean(tf_only, "in_spikes_total"),
        "tf_only_mean_in_last_ms": _mean(tf_only, "in_last_ms"),
        "tf_only_unseen_speaker_count": sum(1 for r in tf_only if not r["seen_speaker"]),
        "tf_only_by_language": dict(Counter(r["language"] for r in tf_only)),
        "tf_only_top_digits": Counter(r["digit_name"] for r in tf_only).most_common(6),
    }

    return {
        "ais_mode": ais_mode,
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 2),
        "accounting": net.accounting().to_dict(),
        "confusion": analyze_confusion(y_te, preds_te),
        "speakers": analyze_speakers(y_te, preds_te, spk_te, train_speakers),
        "silent_vs_firing": silent_vs_firing,
        "firing_profile": firing_profile,
        "stage_tracing": stage_trace,
        "per_window_stage_tracing": win_stage_trace,
        "three_decoder_unseen_speakers": three_dec,
        "readout_norm_drift": norm_drift,
        "readout_weights": analyze_readout_weights(net),
        "transformer_overlap": tf_overlap,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--seed", type=int, default=61011)
    p.add_argument("--max-train", type=int, default=200)
    p.add_argument("--max-test", type=int, default=100)
    p.add_argument("--precision", default="cpu_float64")
    p.add_argument("--ram-floor-gb", type=float, default=1.5)
    args = p.parse_args()

    seed = validate_phase6_seed(args.seed)
    avail = check_ram_floor(args.ram_floor_gb)
    print(f"[Failure Trace] seed={seed} max_tr={args.max_train} max_te={args.max_test} avail_ram={avail:.2f}GB")

    data_dir = Path(args.data_dir)
    train_all = load_shd_split(data_dir / "shd_train.h5.gz")
    test_all = load_shd_split(data_dir / "shd_test.h5.gz")
    tr_full, _val_full = make_speaker_val_split(train_all)

    rng = np.random.default_rng(seed)
    tr_sub = stratified_subsample(tr_full, args.max_train, rng)
    te_sub = stratified_subsample(test_all, args.max_test, rng)
    train_speakers = set(int(s.speaker) for s in tr_sub)

    x_tr = [bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700)[0] for s in tr_sub]
    x_te = [bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700)[0] for s in te_sub]
    y_tr = np.array([int(s.label) for s in tr_sub], dtype=np.int64)
    y_te = np.array([int(s.label) for s in te_sub], dtype=np.int64)

    tf_acc, tf_preds, tf_params = train_and_predict_transformer(
        x_tr, y_tr, x_te, y_te, target_params=23572, seed=seed, epochs=15
    )
    print(f"  Transformer baseline acc={tf_acc:.4f} params={tf_params}")

    results: Dict[str, Any] = {
        "phase": "v0.8.0-phase6-shd-failure-trace",
        "seed": seed,
        "n_train": len(tr_sub),
        "n_test": len(te_sub),
        "precision_mode": args.precision,
        "transformer_baseline": {"test_acc": tf_acc, "params": tf_params},
        "conditions": {},
    }

    for ais_mode in ("minimal_na", "adex"):
        check_ram_floor(args.ram_floor_gb)
        print(f"  Tracing {ais_mode} (seed={seed}) ...")
        res = trace_ais_mode(
            ais_mode, seed, tr_sub, te_sub, x_tr, x_te, train_speakers, tf_preds, args.precision
        )
        results["conditions"][ais_mode] = res
        print(
            f"    done {ais_mode} ({res['elapsed_s']}s): acc={res['confusion']['overall_acc']:.4f} "
            f"silent={res['silent_vs_firing']['n_silent']}/{len(te_sub)} "
            f"mean_spk={res['firing_profile']['mean_output_spikes']:.1f} "
            f"dend->ais={res['stage_tracing']['bottlenecks']['dend_to_ais']:+.4f}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Failure Trace] Wrote {out_path}")


if __name__ == "__main__":
    main()
