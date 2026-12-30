"""Phase 5C.4 WP3: P2 shared-knowledge consolidation across 15 dev seeds (801-805, 811-815, and fresh 821-825).

Primary reference: B2_1_H_selective_tag_q50_p2.
Compares against H routing-only, existing H_WC_CtxFastSlow, H full-plasticity + selective tagging (+/- dcaap_m),
new opt-in weight_shared_knowledge_mode (shared w_slow + selectively tagged protected synapses + context residuals
ONLY on protected synapses), and G/FastSlow controls.
Confirmation seeds 901-910 remain strictly locked.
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
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS_OLD = [801, 802, 803, 804, 805, 811, 812, 813, 814, 815]
SEEDS_NEW = [821, 822, 823, 824, 825]
SEEDS = SEEDS_OLD + SEEDS_NEW
PAIR = "P2_Cap7_PartialConflict_Reuse"
BUDGETS = [6, 12, 30, 60]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C4_WP3_P2_SHARED.json")


def aulc(curve: Dict[int, float]) -> float:
    return float(np.mean([curve[k] for k in BUDGETS]))


def ci95(vals: List[float]) -> Tuple[float, float]:
    n = len(vals)
    if n < 2:
        m = float(vals[0]) if vals else 0.0
        return (m, m)
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    # t_0.975 for df=14 is 2.1448, df=9 is 2.2622, df=4 is 2.7764
    t_map = {4: 2.7764, 9: 2.2622, 14: 2.1448}
    tcrit = t_map.get(n - 1, 1.96)
    return (round(m - tcrit * se, 4), round(m + tcrit * se, 4))


def eval_p2_config(args: Tuple[str, Phase5Config]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, cfg = args
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]
    B = len(SEEDS)

    # 1) Transfer run (batched B=15, exact Phase 5C.3 WP-B protocol: full len(train_a), inferred-context primary eval)
    bnet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    for i in range(len(datasets[0]["train_a"])):
        bnet.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    res_a_pre = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)
    acc_a_pre = [float(r["acc"]) for r in res_a_pre]

    bnet.consolidate_routing()
    bnet.consolidate_weights()

    # Snapshot pre-Task-B anchors
    w_anchor_snap = bnet.w_anchor.copy() if bnet.w_anchor is not None else bnet.w.detach().cpu().numpy().copy()
    w_omega_snap = bnet.w_omega.copy() if bnet.w_omega is not None else np.zeros_like(w_anchor_snap)

    b_curves_tr = [{} for _ in range(B)]
    ctx_hits_b = np.zeros(B, dtype=np.float64)
    for i in range(60):
        outs = bnet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
        for bi, o in enumerate(outs):
            if "context_state" in o and int(np.argmax(o["context_state"])) == 1:
                ctx_hits_b[bi] += 1.0
        step = i + 1
        if step in BUDGETS:
            rb = bnet.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)
            for bi in range(B):
                b_curves_tr[bi][step] = float(rb[bi]["acc"])

    res_a_post_inf = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)
    res_a_post_ora = bnet.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=True)
    res_b_post_ora = bnet.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=True)

    acc_a_post = [float(r["acc"]) for r in res_a_post_inf]
    acc_b60 = [b_curves_tr[bi][60] for bi in range(B)]
    joint = [0.5 * (acc_a_post[bi] + acc_b60[bi]) for bi in range(B)]
    fgt = [acc_a_pre[bi] - acc_a_post[bi] for bi in range(B)]
    inf_gap_a = [float(res_a_post_ora[bi]["acc"]) - float(res_a_post_inf[bi]["acc"]) for bi in range(B)]
    inf_gap_b = [float(res_b_post_ora[bi]["acc"]) - float(acc_b60[bi]) for bi in range(B)]
    ctx_acc_a = [float(r.get("ctx_acc", 0.0)) for r in res_a_post_inf]
    ctx_acc_b = [float(ctx_hits_b[bi] / 60.0) for bi in range(B)]

    # Weight drift & protected-weight utilization diagnostics
    w_post_slow = bnet.w_slow.copy() if bnet.w_slow is not None else bnet.w.detach().cpu().numpy().copy()
    w_ctx_post = bnet.w_ctx.copy() if bnet.w_ctx is not None else None
    frac_prot_list, drift_prot_list, drift_plas_list, util_prot_w_list = [], [], [], []
    ctx_prot_mag_list, ctx_untag_mag_list = [], []
    for bi in range(B):
        om = w_omega_snap[bi]
        prot = om > 0.1
        plas = ~prot
        frac_prot_list.append(float(np.mean(prot)))
        dw_b = np.abs(w_post_slow[bi] - w_anchor_snap[bi])
        drift_prot_list.append(float(np.mean(dw_b[prot])) if np.any(prot) else 0.0)
        drift_plas_list.append(float(np.mean(dw_b[plas])) if np.any(plas) else 0.0)
        util_prot_w_list.append(float(np.mean(np.abs(w_post_slow[bi, prot]))) if np.any(prot) else 0.0)
        if w_ctx_post is not None:
            cmag = np.mean(np.abs(w_ctx_post[bi]), axis=0)
            ctx_prot_mag_list.append(float(np.mean(cmag[prot])) if np.any(prot) else 0.0)
            ctx_untag_mag_list.append(float(np.mean(cmag[plas])) if np.any(plas) else 0.0)
        else:
            ctx_prot_mag_list.append(0.0)
            ctx_untag_mag_list.append(0.0)

    # 2) Identical architecture from scratch on Task B for Delta-AULC
    snet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    b_curves_sc = [{} for _ in range(B)]
    for i in range(60):
        snet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
        step = i + 1
        if step in BUDGETS:
            rb = snet.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)
            for bi in range(B):
                b_curves_sc[bi][step] = float(rb[bi]["acc"])

    daulc_seeds = [aulc(b_curves_tr[bi]) - aulc(b_curves_sc[bi]) for bi in range(B)]
    b60_sc = [b_curves_sc[bi][60] for bi in range(B)]

    def agg_slice(idxs: List[int]) -> Dict[str, Any]:
        ds_sub = [daulc_seeds[i] for i in idxs]
        n_pos = int(sum(1 for d in ds_sub if d > 0.0))
        n_neg = int(sum(1 for d in ds_sub if d < 0.0))
        return {
            "n": len(idxs),
            "A_pre": round(float(np.mean([acc_a_pre[i] for i in idxs])), 4),
            "A_post": round(float(np.mean([acc_a_post[i] for i in idxs])), 4),
            "Fgt": round(float(np.mean([fgt[i] for i in idxs])), 4),
            "B60": round(float(np.mean([acc_b60[i] for i in idxs])), 4),
            "B60_scratch": round(float(np.mean([b60_sc[i] for i in idxs])), 4),
            "Joint": round(float(np.mean([joint[i] for i in idxs])), 4),
            "dAULC": round(float(np.mean(ds_sub)), 4),
            "dAULC_ci95": list(ci95(ds_sub)),
            "pos": f"{n_pos}/{len(idxs)}",
            "neg": n_neg,
            "worst_neg": round(float(min(ds_sub)), 4),
            "B_curve": {str(k): round(float(np.mean([b_curves_tr[i][k] for i in idxs])), 4) for k in BUDGETS},
            "B_curve_scratch": {str(k): round(float(np.mean([b_curves_sc[i][k] for i in idxs])), 4) for k in BUDGETS},
            "infGap_A": round(float(np.mean([inf_gap_a[i] for i in idxs])), 4),
            "infGap_B": round(float(np.mean([inf_gap_b[i] for i in idxs])), 4),
            "ctx_acc_A": round(float(np.mean([ctx_acc_a[i] for i in idxs])), 4),
            "ctx_acc_B": round(float(np.mean([ctx_acc_b[i] for i in idxs])), 4),
        }

    acct = dataclasses.asdict(Phase5TransferNetwork(cfg, init_seeds[0]).accounting())

    return {
        "label": label,
        "all15": agg_slice(list(range(15))),
        "old10": agg_slice(list(range(10))),
        "fresh5": agg_slice(list(range(10, 15))),
        "weight_diagnostics": {
            "frac_protected": round(float(np.mean(frac_prot_list)), 4),
            "mean_drift_protected": round(float(np.mean(drift_prot_list)), 5),
            "mean_drift_plastic": round(float(np.mean(drift_plas_list)), 5),
            "mean_abs_w_protected": round(float(np.mean(util_prot_w_list)), 4),
            "mean_abs_wctx_protected": round(float(np.mean(ctx_prot_mag_list)), 5),
            "mean_abs_wctx_untagged": round(float(np.mean(ctx_untag_mag_list)), 5),
        },
        "accounting": acct,
        "per_seed": {
            str(SEEDS[bi]): {
                "A_post": round(acc_a_post[bi], 4),
                "B60": round(acc_b60[bi], 4),
                "Joint": round(joint[bi], 4),
                "Fgt": round(fgt[bi], 4),
                "dAULC": round(daulc_seeds[bi], 4),
                "infGap_A": round(inf_gap_a[bi], 4),
                "infGap_B": round(inf_gap_b[bi], 4),
            }
            for bi in range(B)
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    h_ctx = cfgs["H_WC_CtxFastSlow"]

    def mk(base, name, **kw):
        return dataclasses.replace(base, name=name, **kw)

    jobs: List[Tuple[str, Phase5Config]] = [
        # Primary reference
        ("B2_1_H_selective_tag_q50_p2", mk(h_ctx, "B2_1_H_seltag", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0)),
        # Required comparisons
        ("H_routing_only", cfgs["H_U6_DCaAP_CtxGated_STCConsolidated"]),
        ("H_WC_CtxFastSlow_existing", h_ctx),
        ("H_FullPlast_SelTag", mk(h_ctx, "H_fp_seltag", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True)),
        ("H_FullPlast_SelTag_dcaapM", mk(h_ctx, "H_fp_seltag_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)),
        # Phase 5C.4 opt-in Shared-Knowledge Base + selective protection + context residuals ONLY on protected synapses
        ("H_SharedKB_SelTag", mk(h_ctx, "H_skb_seltag", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_shared_knowledge_mode=True)),
        ("H_SharedKB_FullPlast_SelTag", mk(h_ctx, "H_skb_fp_seltag", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, weight_shared_knowledge_mode=True)),
        ("H_SharedKB_SelTag_dcaapM", mk(h_ctx, "H_skb_seltag_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_shared_knowledge_mode=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)),
        ("H_SharedKB_FullPlast_dcaapM", mk(h_ctx, "H_skb_fp_m", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, weight_shared_knowledge_mode=True, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)),
        # Controls
        ("G_routing_only", cfgs["G_U6_DCaAP_STCConsolidated"]),
        ("G_WeightOnly_CtxFS", cfgs["G_WeightOnly_CtxFS"]),
        ("H_WC_FastSlow_nonctx", cfgs["H_WC_FastSlow"]),
    ]

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(eval_p2_config, jobs))

    by_name = {r["label"]: r for r in rows}
    OUT_PATH.write_text(json.dumps({"pair": PAIR, "seeds_old": SEEDS_OLD, "seeds_new": SEEDS_NEW, "results": by_name, "elapsed_s": round(time.time() - t0, 2)}, indent=2) + "\n", encoding="utf-8")

    print(f"=== WP3 P2 Shared-Knowledge Consolidation (15 dev seeds: 801-805, 811-815, 821-825; {time.time()-t0:.1f}s) ===")
    print(f"{'Config':28s} | {'Joint':5s} | {'Fgt':6s} | {'B60':5s} | {'dAULC15':7s} | {'Pos15':5s} | {'CI95 (15)':17s} | {'dAULC_f5':8s} | {'Prot%':5s} | {'|wctxU|':7s} | {'infGap(A,B)':13s}")
    print("-" * 138)
    for r in rows:
        a = r["all15"]
        f5 = r["fresh5"]
        wd = r["weight_diagnostics"]
        ci_s = f"[{a['dAULC_ci95'][0]:+.4f},{a['dAULC_ci95'][1]:+.4f}]"
        ig = f"({a['infGap_A']:+.3f},{a['infGap_B']:+.3f})"
        print(f"{r['label']:28s} | {a['Joint']:5.3f} | {a['Fgt']:+6.3f} | {a['B60']:5.3f} | {a['dAULC']:+7.4f} | {a['pos']:5s} | {ci_s:17s} | {f5['dAULC']:+8.4f} | {100*wd['frac_protected']:5.1f} | {wd['mean_abs_wctx_untagged']:7.5f} | {ig:13s}")


if __name__ == "__main__":
    main()

