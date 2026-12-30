"""Phase 5C.4 WP4: Controlled cross-task interaction (common architecture on P2 and P3H_Dev_L1, separately identifiable).

Tests whether the best P2 consolidation configs and best P3-H temporal config (dcaap_m, tau_m=2ms)
coexist in ONE common architecture with identical neuron & synapse engines (no task-specific bespoke variants).
Also measures:
  1. Protected-synapse availability & utilization on P3H_Dev_L1 vs P2.
  2. Whether weight_shared_knowledge_mode eliminates context-split interference on P3H_Dev_L1.
  3. Whether dcaap_m changes which synapses become important (cosine & Jaccard overlap of omega tags vs static dCaAP).
Seeds: 821-825 on P3H_Dev_L1 (and P2 cross-referenced from WP3 15-seed + 5-seed fresh). 901-910 locked.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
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
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [821, 822, 823, 824, 825]
BUDGETS = [6, 12, 30, 60]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C4_WP4_INTERACTION.json")


def aulc(curve: Dict[int, float]) -> float:
    return float(np.mean([curve[k] for k in BUDGETS]))


def eval_common_on_p3h(args: Tuple[str, Phase5Config]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, cfg = args
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset("P3H_Dev_L1", sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]
    B = len(SEEDS)

    # Transfer path (inferred context, full train_a)
    bnet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    for i in range(len(datasets[0]["train_a"])):
        bnet.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    res_a_pre = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)
    acc_a_pre = [float(r["acc"]) for r in res_a_pre]

    bnet.consolidate_routing()
    bnet.consolidate_weights()
    w_omega_snap = bnet.w_omega.copy() if bnet.w_omega is not None else np.zeros((B, bnet.E), dtype=np.float64)
    w_anchor_snap = bnet.w_anchor.copy() if bnet.w_anchor is not None else bnet.w.detach().cpu().numpy().copy()

    b_tr = [{} for _ in range(B)]
    for i in range(60):
        bnet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
        step = i + 1
        if step in BUDGETS:
            rb = bnet.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)
            for bi in range(B):
                b_tr[bi][step] = float(rb[bi]["acc"])

    res_a_post = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)
    acc_a_post = [float(r["acc"]) for r in res_a_post]
    acc_b60 = [b_tr[bi][60] for bi in range(B)]
    joint = [0.5 * (acc_a_post[bi] + acc_b60[bi]) for bi in range(B)]
    fgt = [acc_a_pre[bi] - acc_a_post[bi] for bi in range(B)]

    # Diagnostics
    w_slow_post = bnet.w_slow.copy() if bnet.w_slow is not None else bnet.w.detach().cpu().numpy().copy()
    w_ctx_post = bnet.w_ctx.copy() if bnet.w_ctx is not None else None
    prot_frac = float(np.mean(w_omega_snap > 0.1))
    wctx_untag = 0.0
    wctx_prot = 0.0
    if w_ctx_post is not None:
        u_vals, p_vals = [], []
        for bi in range(B):
            pm = w_omega_snap[bi] > 0.1
            cm = np.mean(np.abs(w_ctx_post[bi]), axis=0)
            if np.any(pm):
                p_vals.append(float(np.mean(cm[pm])))
            if np.any(~pm):
                u_vals.append(float(np.mean(cm[~pm])))
        wctx_prot = float(np.mean(p_vals)) if p_vals else 0.0
        wctx_untag = float(np.mean(u_vals)) if u_vals else 0.0

    # Scratch baseline (identical architecture)
    snet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    b_sc = [{} for _ in range(B)]
    for i in range(60):
        snet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
        step = i + 1
        if step in BUDGETS:
            rb = snet.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)
            for bi in range(B):
                b_sc[bi][step] = float(rb[bi]["acc"])

    daulc_seeds = [aulc(b_tr[bi]) - aulc(b_sc[bi]) for bi in range(B)]
    acct = dataclasses.asdict(Phase5TransferNetwork(cfg, init_seeds[0]).accounting())

    return {
        "label": label,
        "A_pre": round(float(np.mean(acc_a_pre)), 4),
        "A_post": round(float(np.mean(acc_a_post)), 4),
        "Fgt": round(float(np.mean(fgt)), 4),
        "B60": round(float(np.mean(acc_b60)), 4),
        "B60_scratch": round(float(np.mean([b_sc[bi][60] for bi in range(B)])), 4),
        "Joint": round(float(np.mean(joint)), 4),
        "dAULC": round(float(np.mean(daulc_seeds)), 4),
        "dAULC_pos": f"{sum(1 for d in daulc_seeds if d > 0.0)}/{B}",
        "prot_frac": round(prot_frac, 4),
        "wctx_prot": round(wctx_prot, 5),
        "wctx_untag": round(wctx_untag, 5),
        "w_omega_per_seed": [[round(float(x), 5) for x in w_omega_snap[bi]] for bi in range(B)],
        "accounting": acct,
        "per_seed": {
            str(SEEDS[bi]): {"A_post": round(acc_a_post[bi], 4), "B60": round(acc_b60[bi], 4), "Joint": round(joint[bi], 4), "Fgt": round(fgt[bi], 4), "dAULC": round(daulc_seeds[bi], 4)}
            for bi in range(B)
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    h_ctx = cfgs["H_WC_CtxFastSlow"]
    g_lrn = cfgs["G_U6_DCaAP_STCConsolidated"]

    def mk(base, name, **kw):
        return dataclasses.replace(base, name=name, **kw)

    # All tested on P3H_Dev_L1 with two_window_dend (principal reference) using ONE common architecture
    jobs = [
        ("Common_G_dcaapM_ref", mk(g_lrn, "c_g_m", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend")),
        ("Common_B2_1_SelTag_static", mk(h_ctx, "c_b21_stat", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, temporal_feature_mode="two_window_dend")),
        ("Common_B2_1_SelTag_dcaapM", mk(h_ctx, "c_b21_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend")),
        ("Common_FullPlast_SelTag_dcaapM", mk(h_ctx, "c_fp_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_SelTag_static", mk(h_ctx, "c_skb_stat", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_shared_knowledge_mode=True, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_SelTag_dcaapM", mk(h_ctx, "c_skb_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_shared_knowledge_mode=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_FullPlast_dcaapM", mk(h_ctx, "c_skb_fp_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, weight_shared_knowledge_mode=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_FullPlast_dcaapM_st30", mk(h_ctx, "c_skb_fp_m_s30", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, weight_shared_knowledge_mode=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, routing_freeze_first_n_trials=30, temporal_feature_mode="two_window_dend")),
    ]

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(eval_common_on_p3h, jobs))
    by_name = {r["label"]: r for r in rows}

    # Measure whether dcaap_m changes which connections become important (omega tag cosine & Jaccard vs static)
    om_stat = np.array(by_name["Common_B2_1_SelTag_static"]["w_omega_per_seed"])
    om_m = np.array(by_name["Common_B2_1_SelTag_dcaapM"]["w_omega_per_seed"])
    cos_list, jacc_list = [], []
    for bi in range(len(SEEDS)):
        a, b = om_stat[bi], om_m[bi]
        cos_list.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        ma, mb = a > 0.1, b > 0.1
        inter = float(np.sum(ma & mb))
        union = float(np.sum(ma | mb))
        jacc_list.append(inter / max(1.0, union))

    importance_shift = {
        "static_vs_dcaapM_omega_cosine": round(float(np.mean(cos_list)), 4),
        "static_vs_dcaapM_top_tag_jaccard": round(float(np.mean(jacc_list)), 4),
        "per_seed_cosine": [round(x, 4) for x in cos_list],
        "per_seed_jaccard": [round(x, 4) for x in jacc_list],
    }

    # Cross-reference WP3 P2 metrics for side-by-side common-architecture summary (kept strictly separate!)
    wp3 = json.loads(Path("docs/validation/V0_8_0_PHASE5C4_WP3_P2_SHARED.json").read_text(encoding="utf-8"))["results"]
    p2_map = {
        "Common_B2_1_SelTag_static": "B2_1_H_selective_tag_q50_p2",
        "Common_FullPlast_SelTag_dcaapM": "H_FullPlast_SelTag_dcaapM",
        "Common_SharedKB_SelTag_static": "H_SharedKB_SelTag",
        "Common_SharedKB_SelTag_dcaapM": "H_SharedKB_SelTag_dcaapM",
        "Common_SharedKB_FullPlast_dcaapM": "H_SharedKB_FullPlast_dcaapM",
    }

    OUT_PATH.write_text(json.dumps({
        "p3h_seeds": SEEDS,
        "p3h_results": by_name,
        "dcaap_importance_shift_p3h": importance_shift,
        "p2_crossref_keys": p2_map,
        "elapsed_s": round(time.time() - t0, 2),
    }, indent=2) + "\n", encoding="utf-8")

    print(f"=== WP4 Controlled Cross-Task Interaction on P3H_Dev_L1 (seeds 821-825, {time.time()-t0:.1f}s) ===")
    print(f"{'Common Architecture':36s} | {'P3H A':5s} | {'P3H B60':7s} | {'P3H J':5s} | {'P3H dAULC':9s} | {'Pos':3s} | {'|wctxU|':7s} || {'P2 J15':6s} | {'P2 Fgt':6s} | {'P2 dAULC15':10s}")
    print("-" * 124)
    for r in rows:
        k = r["label"]
        p2k = p2_map.get(k)
        if p2k and p2k in wp3:
            p2a = wp3[p2k]["all15"]
            p2_str = f"{p2a['Joint']:6.3f} | {p2a['Fgt']:+6.3f} | {p2a['dAULC']:+10.4f}"
        else:
            p2_str = "  n/a  |   n/a  |     n/a   "
        print(f"{k:36s} | {r['A_post']:5.3f} | {r['B60']:7.3f} | {r['Joint']:5.3f} | {r['dAULC']:+9.4f} | {r['dAULC_pos']:3s} | {r['wctx_untag']:7.5f} || {p2_str}")
    print("-" * 124)
    print(f"dCaAP importance shift (static vs dcaap_m on P3H): omega cosine={importance_shift['static_vs_dcaapM_omega_cosine']}, top-tag Jaccard={importance_shift['static_vs_dcaapM_top_tag_jaccard']}")


if __name__ == "__main__":
    main()

