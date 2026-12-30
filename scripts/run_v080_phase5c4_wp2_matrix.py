"""Phase 5C.4 WP2: Full routing x dendrite x readout matrix + staged routing + parameter-matched conventional readouts + original P3 replication control.

Fresh dev seeds: 821-825 (901-910 strictly locked).
Uses BatchedPhase5TransferNetwork (cpu_float64) with official build_phase5c2_configs.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [821, 822, 823, 824, 825]
BUDGETS = [6, 12, 30, 60]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C4_WP2_MATRIX.json")


def aulc(curve: Dict[int, float]) -> float:
    xs = sorted(curve.keys())
    area = 0.0
    for i in range(len(xs) - 1):
        area += 0.5 * (curve[xs[i]] + curve[xs[i + 1]]) * (xs[i + 1] - xs[i])
    return area / float(xs[-1] - xs[0])


def matched_logistic_eval(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> Tuple[float, int]:
    """Parameter-matched 2-class linear readout (exact same 2*D + 2 params as H3 online readout)."""
    D = X_tr.shape[1]
    n_params = 2 * D + 2
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A_tr = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    A_te = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    Y_oh = np.zeros((len(y_tr), 2), dtype=np.float64)
    Y_oh[np.arange(len(y_tr)), y_tr] = 1.0
    reg = 1.0 * np.eye(D + 1)
    reg[-1, -1] = 1e-6
    W = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Y_oh)  # [D+1, 2] -> exact 2*(D+1) params
    preds = np.argmax(A_te @ W, axis=1)
    return float(np.mean(preds == y_te)), n_params


def extract_dend_features_batched(bnet: BatchedPhase5TransferNetwork, trial_lists: List[List[Any]]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract the exact dendritic readout feature vector seen by the online H3 readout via lockstep _forward_eval_chunk."""
    B = bnet.B
    N = len(trial_lists[0])
    flat_members = [b for b in range(B) for _ in range(N)]
    flat_exs = [trial_lists[b][n] for b in range(B) for n in range(N)]
    c_vecs = None
    if bnet.ctx_routing_logits is not None or bnet.w_ctx is not None:
        c_vecs = np.zeros((B * N, bnet.num_contexts), dtype=np.float64)
        for idx, (b, ex) in enumerate(zip(flat_members, flat_exs)):
            c_vecs[idx], _ = bnet._infer_context_member(b, ex.spikes, oracle_context=None)
    early_c, late_c, cnt_c, vs_c, vd_c, extra = bnet._forward_eval_chunk(flat_members, flat_exs, c_vecs=c_vecs)
    need_temp = bnet.cfg.temporal_feature_mode != "peak_only"
    need_q4 = bnet.cfg.temporal_feature_mode == "four_window_dend"
    feats_b: List[List[np.ndarray]] = [[] for _ in range(B)]
    ys_b: List[List[int]] = [[] for _ in range(B)]
    for idx, (b, ex) in enumerate(zip(flat_members, flat_exs)):
        rf = bnet._build_readout_features_member(
            cnt_c[idx], early_c[idx], late_c[idx], vs_c[idx], vd_c[idx],
            t_peak_dend=extra[0][idx] if (need_temp and extra is not None) else None,
            dur_m55=extra[1][idx] if (need_temp and extra is not None) else None,
            integ_dend=extra[2][idx] if (need_temp and extra is not None) else None,
            v_dend_early=extra[3][idx] if (need_temp and extra is not None) else None,
            v_dend_late=extra[4][idx] if (need_temp and extra is not None) else None,
            v_dend_q4=extra[5][idx] if (need_q4 and extra is not None and extra[5] is not None) else None,
        )
        feats_b[b].append(np.asarray(rf, dtype=np.float64))
        ys_b[b].append(int(ex.label))
    return [np.vstack(f) for f in feats_b], [np.array(y, dtype=np.int64) for y in ys_b]


def eval_config(args: Tuple[str, str, Phase5Config, bool]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, pair_id, cfg, do_matched_readout = args
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset(pair_id, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]

    # 1) Transfer run: Train A (60) -> Consolidate -> Train B (60), eval at budgets 6/12/30/60
    bnet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    for i in range(60):
        bnet.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    res_a_pre = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets])
    acc_a_pre = [float(r["acc"]) for r in res_a_pre]

    bnet.consolidate_routing()
    bnet.consolidate_weights()

    b_curves_tr = [{ } for _ in SEEDS]
    for i in range(60):
        bnet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
        step = i + 1
        if step in BUDGETS:
            rb = bnet.evaluate_trials_batch([ds["test_b"] for ds in datasets])
            for bi in range(len(SEEDS)):
                b_curves_tr[bi][step] = float(rb[bi]["acc"])

    res_a_post = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets])
    acc_a_post = [float(r["acc"]) for r in res_a_post]
    acc_b60 = [b_curves_tr[bi][60] for bi in range(len(SEEDS))]
    joint = [0.5 * (acc_a_post[bi] + acc_b60[bi]) for bi in range(len(SEEDS))]
    fgt = [acc_a_pre[bi] - acc_a_post[bi] for bi in range(len(SEEDS))]

    # Parameter-matched conventional readout on IDENTICAL dendritic features (if requested)
    matched_conv_b = None
    matched_conv_params = None
    if do_matched_readout:
        Xtr_b, ytr_b = extract_dend_features_batched(bnet, [ds["train_b"] for ds in datasets])
        Xte_b, yte_b = extract_dend_features_batched(bnet, [ds["test_b"] for ds in datasets])
        m_accs = []
        for bi in range(len(SEEDS)):
            ma, mp = matched_logistic_eval(Xtr_b[bi], ytr_b[bi], Xte_b[bi], yte_b[bi])
            m_accs.append(ma)
            matched_conv_params = mp
        matched_conv_b = round(float(np.mean(m_accs)), 4)

    # 2) Identical architecture from scratch on Task B for Delta-AULC
    snet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    b_curves_sc = [{} for _ in SEEDS]
    for i in range(60):
        snet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
        step = i + 1
        if step in BUDGETS:
            rb = snet.evaluate_trials_batch([ds["test_b"] for ds in datasets])
            for bi in range(len(SEEDS)):
                b_curves_sc[bi][step] = float(rb[bi]["acc"])

    daulc_seeds = [aulc(b_curves_tr[bi]) - aulc(b_curves_sc[bi]) for bi in range(len(SEEDS))]
    b60_sc = [b_curves_sc[bi][60] for bi in range(len(SEEDS))]
    pos_seeds = int(sum(1 for d in daulc_seeds if d > 0.0))

    # Param & state accounting via scalar wrapper
    from unified_neuron_synapse.network.phase5_transfer import Phase5TransferNetwork
    acct = dataclasses.asdict(Phase5TransferNetwork(cfg, init_seeds[0]).accounting())

    return {
        "label": label,
        "pair": pair_id,
        "routing_mode": cfg.routing_mode,
        "dendritic_mode": cfg.dendritic_mode,
        "dcaap_use_m_kinetics": cfg.dcaap_use_m_kinetics,
        "temporal_feature_mode": cfg.temporal_feature_mode,
        "routing_freeze_first_n_trials": cfg.routing_freeze_first_n_trials,
        "A_pre": round(float(np.mean(acc_a_pre)), 4),
        "A_post": round(float(np.mean(acc_a_post)), 4),
        "Fgt": round(float(np.mean(fgt)), 4),
        "B60": round(float(np.mean(acc_b60)), 4),
        "B60_scratch": round(float(np.mean(b60_sc)), 4),
        "Joint": round(float(np.mean(joint)), 4),
        "dAULC": round(float(np.mean(daulc_seeds)), 4),
        "dAULC_pos": f"{pos_seeds}/{len(SEEDS)}",
        "B_curve": {str(k): round(float(np.mean([b_curves_tr[bi][k] for bi in range(len(SEEDS))])), 4) for k in BUDGETS},
        "B_curve_scratch": {str(k): round(float(np.mean([b_curves_sc[bi][k] for bi in range(len(SEEDS))])), 4) for k in BUDGETS},
        "matched_conv_readout_B": matched_conv_b,
        "matched_conv_readout_params": matched_conv_params,
        "accounting": acct,
        "per_seed": {
            str(SEEDS[bi]): {
                "A_post": round(acc_a_post[bi], 4),
                "B60": round(acc_b60[bi], 4),
                "Joint": round(joint[bi], 4),
                "Fgt": round(fgt[bi], 4),
                "dAULC": round(daulc_seeds[bi], 4),
            }
            for bi in range(len(SEEDS))
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    a_fix = cfgs["A_U4_Ref"]
    g_lrn = cfgs["G_U6_DCaAP_STCConsolidated"]

    def mk(base, name, **kw):
        return dataclasses.replace(base, name=name, **kw)

    jobs: List[Tuple[str, str, Phase5Config, bool]] = [
        # --- P3H_Dev_L1 Full Routing x Dendrite x Readout Matrix ---
        # Two-window (principal reference)
        ("P3H_fix_lin_2w", "P3H_Dev_L1", mk(a_fix, "p3h_fix_lin_2w", dendritic_mode="linear", temporal_feature_mode="two_window_dend"), True),
        ("P3H_fix_stat_2w", "P3H_Dev_L1", mk(a_fix, "p3h_fix_stat_2w", dendritic_mode="gidon_dcaap", temporal_feature_mode="two_window_dend"), True),
        ("P3H_fix_dcaapM_2w", "P3H_Dev_L1", mk(a_fix, "p3h_fix_m_2w", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend"), True),
        ("P3H_lrn_lin_2w", "P3H_Dev_L1", mk(g_lrn, "p3h_lrn_lin_2w", dendritic_mode="linear", temporal_feature_mode="two_window_dend"), True),
        ("P3H_lrn_stat_2w", "P3H_Dev_L1", mk(g_lrn, "p3h_lrn_stat_2w", dendritic_mode="gidon_dcaap", temporal_feature_mode="two_window_dend"), True),
        ("P3H_lrn_dcaapM_2w", "P3H_Dev_L1", mk(g_lrn, "p3h_lrn_m_2w", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend"), True),
        # Four-window (both fixed and learned)
        ("P3H_fix_lin_4w", "P3H_Dev_L1", mk(a_fix, "p3h_fix_lin_4w", dendritic_mode="linear", temporal_feature_mode="four_window_dend"), True),
        ("P3H_fix_dcaapM_4w", "P3H_Dev_L1", mk(a_fix, "p3h_fix_m_4w", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="four_window_dend"), True),
        ("P3H_lrn_lin_4w", "P3H_Dev_L1", mk(g_lrn, "p3h_lrn_lin_4w", dendritic_mode="linear", temporal_feature_mode="four_window_dend"), True),
        ("P3H_lrn_dcaapM_4w", "P3H_Dev_L1", mk(g_lrn, "p3h_lrn_m_4w", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="four_window_dend"), True),
        # Staged routing schedule (freeze routing first 30 trials per task phase, adaptive last 30; no class-to-branch mapping)
        ("P3H_staged30_dcaapM_2w", "P3H_Dev_L1", mk(g_lrn, "p3h_st30_m_2w", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend", routing_freeze_first_n_trials=30), True),
        ("P3H_staged30_dcaapM_4w", "P3H_Dev_L1", mk(g_lrn, "p3h_st30_m_4w", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="four_window_dend", routing_freeze_first_n_trials=30), True),
        # --- Original P3 Positive Replication Control ---
        ("P3_orig_fix_stat_2w", "P3_TemporalSequence_OrderTransfer", mk(a_fix, "p3_fix_stat", dendritic_mode="gidon_dcaap", temporal_feature_mode="two_window_dend"), False),
        ("P3_orig_fix_dcaapM_2w", "P3_TemporalSequence_OrderTransfer", mk(a_fix, "p3_fix_m", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend"), False),
        ("P3_orig_lrn_stat_2w", "P3_TemporalSequence_OrderTransfer", mk(g_lrn, "p3_lrn_stat", dendritic_mode="gidon_dcaap", temporal_feature_mode="two_window_dend"), False),
        ("P3_orig_lrn_dcaapM_2w", "P3_TemporalSequence_OrderTransfer", mk(g_lrn, "p3_lrn_m", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend"), False),
    ]

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(eval_config, jobs))

    by_name = {r["label"]: r for r in rows}
    # Assert _fix and _lrn produce distinct results
    assert by_name["P3H_fix_dcaapM_2w"]["B60"] != by_name["P3H_lrn_dcaapM_2w"]["B60"], "2w fix vs lrn identical!"
    assert by_name["P3H_fix_dcaapM_4w"]["B60"] != by_name["P3H_lrn_dcaapM_4w"]["B60"], "4w fix vs lrn identical!"
    assert by_name["P3H_fix_lin_2w"]["B60"] != by_name["P3H_lrn_lin_2w"]["B60"], "lin 2w fix vs lrn identical!"

    OUT_PATH.write_text(json.dumps({"seeds": SEEDS, "results": by_name, "elapsed_s": round(time.time() - t0, 2)}, indent=2) + "\n", encoding="utf-8")

    print(f"=== WP2 Routing x Dendrite x Readout Matrix (seeds 821-825, {time.time()-t0:.1f}s) ===")
    print(f"{'Config':24s} | {'A_post':6s} | {'B60':6s} | {'Joint':6s} | {'Fgt':6s} | {'dAULC':7s} | {'Pos':4s} | {'ConvB':6s} | {'Params':6s}")
    print("-" * 98)
    for r in rows:
        cb = f"{r['matched_conv_readout_B']:.3f}" if r["matched_conv_readout_B"] is not None else "  n/a "
        pr = str(r["accounting"]["total_trainable_params"])
        print(f"{r['label']:24s} | {r['A_post']:6.3f} | {r['B60']:6.3f} | {r['Joint']:6.3f} | {r['Fgt']:+6.3f} | {r['dAULC']:+7.4f} | {r['dAULC_pos']:4s} | {cb:6s} | {pr:6s}")


if __name__ == "__main__":
    main()

