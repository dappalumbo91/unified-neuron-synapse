"""Phase 5C.8 WP2: Temporal Information Bottleneck Tracing on P3-H.

Instruments all 8 processing stages on P3H_Dev_L1 across 5 fresh dev seeds [2841..2845]:
  1. Input event streams
  2. Presynaptic release (u, x) and receptor conductance (g_ampa, g_nmda)
  3. Individual dendritic-compartment voltages (K=4 dendrites)
  4. Somatic voltage
  5. AIS membrane voltage
  6. Output spike count
  7. Output spike-time sequence
  8. Downstream readout features and logits (+ actual network predictions)

Fits comparable, deterministic, controlled diagnostic decoders (standardized L2-regularized
linear Ridge classifier AND RBF-kernel Ridge nonlinear check, lambda=1.0) strictly on
Task B train-split activity (60 trials, zero test-label leakage), and scores on identical
held-out Task B test examples (40 trials).
"""
from __future__ import annotations

import dataclasses
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    TrialExample,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [2841, 2842, 2843, 2844, 2845]
CANON = dict(context_signature_mode="pair_focused", context_infer_temp=0.05)
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C8_WP2_TEMPORAL_TRACE.json")
TCRIT4 = 2.7764


def ci95(vals: List[float]) -> List[float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    return [round(m - TCRIT4 * se, 4), round(m + TCRIT4 * se, 4)]


def fit_eval_decoders(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, lam: float = 1.0) -> Dict[str, float]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd

    # Target in {-1, +1}
    t_tr = np.where(y_tr == 1, 1.0, -1.0)

    # 1) Linear L2-regularized Ridge classifier (with unpenalized bias)
    A_tr = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    A_te = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    reg = np.eye(A_tr.shape[1]) * lam
    reg[-1, -1] = 1e-6
    w_lin = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ t_tr)
    pred_lin = (A_te @ w_lin >= 0.0).astype(int)
    acc_lin = float(np.mean(pred_lin == y_te))
    acc_lin_tr = float(np.mean(((A_tr @ w_lin) >= 0.0).astype(int) == y_tr))

    # 2) Nonlinear RBF-kernel Ridge classifier (gamma = 1 / max(1, d), same lam=1.0)
    d = max(1, Z_tr.shape[1])
    gamma = 1.0 / float(d)
    sq_tr = np.sum(Z_tr ** 2, axis=1, keepdims=True)
    D_tr = np.maximum(0.0, sq_tr + sq_tr.T - 2.0 * (Z_tr @ Z_tr.T))
    K_tr = np.exp(-gamma * D_tr)
    alpha = np.linalg.solve(K_tr + lam * np.eye(K_tr.shape[0]), t_tr)

    sq_te = np.sum(Z_te ** 2, axis=1, keepdims=True)
    D_te = np.maximum(0.0, sq_te + sq_tr.T - 2.0 * (Z_te @ Z_tr.T))
    K_te = np.exp(-gamma * D_te)
    pred_rbf = (K_te @ alpha >= 0.0).astype(int)
    acc_rbf = float(np.mean(pred_rbf == y_te))
    return {"linear_test_acc": acc_lin, "linear_train_acc": acc_lin_tr, "rbf_test_acc": acc_rbf}


def extract_stage_features(ex: TrialExample, out: Dict[str, Any]) -> Dict[str, np.ndarray]:
    spk_in = np.asarray(ex.spikes, dtype=np.float64)  # [T, 4]
    T = spk_in.shape[0]
    mid = T // 2
    t_grid = np.arange(T, dtype=np.float64) * 0.5  # ms

    # Stage 1: Input event streams (per channel: total, early, late, center-of-mass time)
    s1 = []
    for ch in range(spk_in.shape[1]):
        c = spk_in[:, ch]
        tot = float(np.sum(c))
        early = float(np.sum(c[:mid]))
        late = float(np.sum(c[mid:]))
        com = float(np.sum(c * t_grid) / tot) if tot > 0 else float(T * 0.5)
        s1.extend([tot, early, late, com])

    tr = out["traces"]
    dg = out["diagnostics"]
    v_out = tr["v_out"]  # [T, num_out, K+2]
    spk_out = tr["spk_out"].astype(np.float64)  # [T, num_out]
    spkt_out = tr["spkt_out"]  # [T, num_out]
    u_tr = tr["u"]  # [T, E]
    x_tr = tr["x"]  # [T, E]
    g_ampa = dg["g_ampa_dend"]  # [T, num_out, K]
    g_nmda = dg["g_nmda_dend"]  # [T, num_out, K]
    num_out = v_out.shape[1]
    K = g_ampa.shape[2]

    # Stage 2: Presynaptic release (u, x) and receptor conductance (g_ampa, g_nmda)
    s2 = []
    for g_arr in (g_ampa, g_nmda):
        for ui in range(num_out):
            for k in range(K):
                seq = g_arr[:, ui, k]
                s2.extend([float(np.mean(seq[:mid])), float(np.mean(seq[mid:])), float(np.max(seq)), float(np.sum(seq))])
    # Presynaptic u, x early/late mean & final
    s2.extend([
        float(np.mean(u_tr[:mid])), float(np.mean(u_tr[mid:])), float(np.std(u_tr[mid:])),
        float(np.mean(x_tr[:mid])), float(np.mean(x_tr[mid:])), float(np.std(x_tr[mid:])),
    ])

    def _v_feats(seq: np.ndarray) -> List[float]:
        rel = np.maximum(0.0, seq + 71.0)
        return [
            float(np.mean(seq[:mid])),
            float(np.mean(seq[mid:])),
            float(np.max(seq)),
            float(np.argmax(seq) * 0.5),
            float(np.sum(rel)),
        ]

    # Stage 3: Dendritic voltages
    s3 = []
    for ui in range(num_out):
        for k in range(K):
            s3.extend(_v_feats(v_out[:, ui, k]))

    # Stage 4: Somatic voltage
    s4 = []
    for ui in range(num_out):
        s4.extend(_v_feats(v_out[:, ui, K]))

    # Stage 5: AIS voltage
    s5 = []
    for ui in range(num_out):
        s5.extend(_v_feats(v_out[:, ui, K + 1]))

    # Stage 6: Output spike count
    counts = np.sum(spk_out, axis=0)  # [num_out]
    s6 = counts.tolist()

    # Stage 7: Output spike-time sequence
    s7 = []
    first_ts = []
    for ui in range(num_out):
        c_tot = float(counts[ui])
        c_early = float(np.sum(spk_out[:mid, ui]))
        c_late = float(np.sum(spk_out[mid:, ui]))
        valid = spkt_out[:, ui][np.isfinite(spkt_out[:, ui])]
        t_first = float(np.min(valid)) if len(valid) > 0 else float(T * 0.5)
        t_last = float(np.max(valid)) if len(valid) > 0 else float(T * 0.5)
        t_mean = float(np.mean(valid)) if len(valid) > 0 else float(T * 0.5)
        first_ts.append(t_first)
        s7.extend([c_tot, c_early, c_late, t_first, t_last, t_mean])
    s7.append(first_ts[0] - first_ts[1])

    # Stage 8a & 8b: Readout features & logits
    s8a = np.asarray(dg["readout_feat"], dtype=np.float64)
    s8b = np.asarray(dg["readout_logits"], dtype=np.float64)

    return {
        "stage1_input_events": np.asarray(s1, dtype=np.float64),
        "stage2_synapse_conductance": np.asarray(s2, dtype=np.float64),
        "stage3_dendritic_voltage": np.asarray(s3, dtype=np.float64),
        "stage4_somatic_voltage": np.asarray(s4, dtype=np.float64),
        "stage5_ais_voltage": np.asarray(s5, dtype=np.float64),
        "stage6_output_spike_count": np.asarray(s6, dtype=np.float64),
        "stage7_output_spike_timing": np.asarray(s7, dtype=np.float64),
        "stage8a_readout_features": s8a,
        "stage8b_readout_logits": s8b,
    }


def trace_condition(cname: str, cfg: Phase5Config) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    ds = [generate_pair_dataset("P3H_Dev_L1", sb) for sb in bundles]
    inits = [sb.model_init_seed for sb in bundles]

    net = BatchedPhase5TransferNetwork(cfg, inits)
    n_train_a = len(ds[0]["train_a"])
    for i in range(n_train_a):
        net.run_trial_batch([d["train_a"][i] for d in ds], learn=True)
    net.consolidate_routing()
    net.consolidate_weights()
    for step in range(60):
        net.run_trial_batch([d["train_b"][step] for d in ds], learn=True)

    # Record Task B train (60 trials) and Task B test (40 trials) with learn=False, inferred context
    stage_names = [
        "stage1_input_events",
        "stage2_synapse_conductance",
        "stage3_dendritic_voltage",
        "stage4_somatic_voltage",
        "stage5_ais_voltage",
        "stage6_output_spike_count",
        "stage7_output_spike_timing",
        "stage8a_readout_features",
        "stage8b_readout_logits",
    ]
    n_tr = len(ds[0]["train_b"])
    n_te = len(ds[0]["test_b"])
    tr_feats: List[Dict[str, List[np.ndarray]]] = [{k: [] for k in stage_names} for _ in SEEDS]
    te_feats: List[Dict[str, List[np.ndarray]]] = [{k: [] for k in stage_names} for _ in SEEDS]
    y_tr = [[int(d["train_b"][i].label) for i in range(n_tr)] for d in ds]
    y_te = [[int(d["test_b"][i].label) for i in range(n_te)] for d in ds]
    net_preds_te: List[List[int]] = [[] for _ in SEEDS]
    ctx_correct_te: List[List[int]] = [[] for _ in SEEDS]
    err_stats = [{"n_err": 0, "err_both_silent": 0, "err_tie_spikes": 0, "err_right_spike_winner": 0, "err_wrong_spike_winner": 0} for _ in SEEDS]

    for i in range(n_tr):
        exs = [d["train_b"][i] for d in ds]
        outs = net.run_trial_batch(exs, learn=False, use_oracle_context=False, record_traces=True, record_full_diagnostics=True)
        for bi in range(len(SEEDS)):
            sf = extract_stage_features(exs[bi], outs[bi])
            for k in stage_names:
                tr_feats[bi][k].append(sf[k])

    for i in range(n_te):
        exs = [d["test_b"][i] for d in ds]
        outs = net.run_trial_batch(exs, learn=False, use_oracle_context=False, record_traces=True, record_full_diagnostics=True)
        for bi in range(len(SEEDS)):
            sf = extract_stage_features(exs[bi], outs[bi])
            for k in stage_names:
                te_feats[bi][k].append(sf[k])
            pred = int(outs[bi]["pred"])
            lbl = int(exs[bi].label)
            net_preds_te[bi].append(pred)
            ctx_correct_te[bi].append(int(int(outs[bi]["context_pred"]) == int(exs[bi].context_id)))
            if pred != lbl:
                es = err_stats[bi]
                es["n_err"] += 1
                c0, c1 = float(sf["stage6_output_spike_count"][0]), float(sf["stage6_output_spike_count"][1])
                if c0 == 0.0 and c1 == 0.0:
                    es["err_both_silent"] += 1
                elif c0 == c1:
                    es["err_tie_spikes"] += 1
                elif (0 if c0 > c1 else 1) == lbl:
                    es["err_right_spike_winner"] += 1
                else:
                    es["err_wrong_spike_winner"] += 1

    per_seed: Dict[str, Any] = {}
    for bi, s in enumerate(SEEDS):
        yt = np.asarray(y_tr[bi], dtype=int)
        ye = np.asarray(y_te[bi], dtype=int)
        st_res = {}
        for k in stage_names:
            Xtr = np.vstack(tr_feats[bi][k])
            Xte = np.vstack(te_feats[bi][k])
            st_res[k] = fit_eval_decoders(Xtr, yt, Xte, ye, lam=1.0)
            st_res[k]["dim"] = int(Xtr.shape[1])
        per_seed[str(s)] = {
            "network_test_acc": float(np.mean(np.asarray(net_preds_te[bi]) == ye)),
            "context_id_acc": float(np.mean(ctx_correct_te[bi])),
            "error_breakdown": err_stats[bi],
            "stages": st_res,
        }

    agg_stages = {}
    for k in stage_names:
        lin_vals = [per_seed[str(s)]["stages"][k]["linear_test_acc"] for s in SEEDS]
        rbf_vals = [per_seed[str(s)]["stages"][k]["rbf_test_acc"] for s in SEEDS]
        agg_stages[k] = {
            "dim": per_seed[str(SEEDS[0])]["stages"][k]["dim"],
            "linear_mean": round(float(np.mean(lin_vals)), 4),
            "linear_ci95": ci95(lin_vals),
            "rbf_mean": round(float(np.mean(rbf_vals)), 4),
            "rbf_ci95": ci95(rbf_vals),
        }
    net_accs = [per_seed[str(s)]["network_test_acc"] for s in SEEDS]
    ctx_accs = [per_seed[str(s)]["context_id_acc"] for s in SEEDS]
    err_tot = {k: int(sum(per_seed[str(s)]["error_breakdown"][k] for s in SEEDS)) for k in err_stats[0]}
    return {
        "condition": cname,
        "effective_g_bar_ampa_nS": float(net.syn_cfg.g_bar_nS),
        "effective_g_bar_nmda_nS": float(net.syn_cfg.g_bar_nmda_nS),
        "network_test_acc_mean": round(float(np.mean(net_accs)), 4),
        "network_test_acc_ci95": ci95(net_accs),
        "context_id_acc_mean": round(float(np.mean(ctx_accs)), 4),
        "error_breakdown_total_5seeds": err_tot,
        "stages": agg_stages,
        "per_seed": per_seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    base5c2 = build_phase5c2_configs(precision="cpu_float64")
    p3_base = dataclasses.replace(
        base5c2["G_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        temporal_feature_mode="two_window_dend",
        routing_mode="learned",
        synapse_profile="default",
        fan_in_per_channel=1,
    )
    conds = [
        ("P3H_minimal_na_nmdaOn_learned", dataclasses.replace(p3_base, name="wp2_mna_on", ais_mode="minimal_na", nmda_enabled=True)),
        ("P3H_minimal_na_nmdaOff_ampaMatched_learned", dataclasses.replace(p3_base, name="wp2_mna_am", ais_mode="minimal_na", nmda_enabled=False, synapse_overrides={"g_bar_ampa_nS": 55.0})),
        ("P3H_adex_nmdaOn_learned", dataclasses.replace(p3_base, name="wp2_adex_on", ais_mode="adex", nmda_enabled=True)),
        ("P3H_adex_nmdaOff_learned", dataclasses.replace(p3_base, name="wp2_adex_off", ais_mode="adex", nmda_enabled=False)),
    ]
    out: Dict[str, Any] = {}
    for cname, cfg in conds:
        res = trace_condition(cname, cfg)
        out[cname] = res
        print(f"WP2 DONE {cname:44s} | net={res['network_test_acc_mean']:.3f} | S1={res['stages']['stage1_input_events']['linear_mean']:.3f} S3_dend={res['stages']['stage3_dendritic_voltage']['linear_mean']:.3f} S5_ais={res['stages']['stage5_ais_voltage']['linear_mean']:.3f} S6_cnt={res['stages']['stage6_output_spike_count']['linear_mean']:.3f} S7_tim={res['stages']['stage7_output_spike_timing']['linear_mean']:.3f} S8a_feat={res['stages']['stage8a_readout_features']['linear_mean']:.3f} ({res['elapsed_s']}s)", flush=True)

    payload = {
        "phase": "5C.8",
        "work_package": "WP2_temporal_information_bottleneck_tracing",
        "pair": "P3H_Dev_L1",
        "seeds": SEEDS,
        "decoder_protocol": "Standardized L2-regularized linear Ridge (lam=1.0) and RBF-kernel Ridge (gamma=1/d, lam=1.0), fitted strictly on Task B train split (60 trials) and scored on identical held-out Task B test split (40 trials), zero test-label leakage.",
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "conditions": out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {OUT_PATH} in {payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
