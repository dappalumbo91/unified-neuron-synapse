"""Phase 5C.3 WP-C: Controlled interaction of individually beneficial WP-A and WP-B mechanisms.

Combines ONLY mechanisms that showed individual benefit:
  - WP-A winner: dcaap_m (dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)
  - WP-B winners: SelTag (weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0)
                  and FullPlast_SelTag (+ weight_ctx_full_plasticity=True, weight_fast_clip=1.0)
Evaluates P2 (10 dev seeds 801-805, 811-815), P3H_Dev_L1 (5 dev seeds 811-815), and original P3 replication (5 dev seeds 811-815).
Seeds 901-910 remain strictly LOCKED. Checkpoints to docs/validation/V0_8_0_PHASE5C3_WPC_INTERACTION.json.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import math
import os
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

SEEDS_10 = [801, 802, 803, 804, 805, 811, 812, 813, 814, 815]
SEEDS_5 = [811, 812, 813, 814, 815]
BUDGETS = (6, 12, 30, 60)
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C3_WPC_INTERACTION.json")


def eval_wpc_job(args: Tuple[str, str, List[int], Phase5Config]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, pair_id, seeds, cfg = args
    t0 = time.time()
    n_s = len(seeds)
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    datasets = [generate_pair_dataset(pair_id, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]

    ref_net = Phase5TransferNetwork(cfg, init_seeds[0])
    acct = dataclasses.asdict(ref_net.accounting())

    # Transfer path
    net = BatchedPhase5TransferNetwork(cfg, init_seeds)
    for i in range(len(datasets[0]["train_a"])):
        net.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    a0_inf = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)]
    net.consolidate_routing()
    net.consolidate_weights()

    r_a = net.routing_distribution(np.tile(np.array([1.0, 0.0]), (n_s, 1))).reshape(n_s, -1)
    b_tr: Dict[int, List[float]] = {}
    for step in range(1, 61):
        net.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        if step in BUDGETS:
            b_tr[step] = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)]

    b60_inf = b_tr[60]
    b60_ora = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=True)]
    a1_inf = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)]
    a1_ora = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=True)]

    r_b = net.routing_distribution(np.tile(np.array([1.0, 0.0]), (n_s, 1))).reshape(n_s, -1)
    cos_r = [float(np.dot(r_a[bi], r_b[bi]) / (np.linalg.norm(r_a[bi]) * np.linalg.norm(r_b[bi]) + 1e-12)) for bi in range(n_s)]

    # Scratch path (identical architecture)
    sc = BatchedPhase5TransferNetwork(cfg, init_seeds)
    b_sc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        if step in BUDGETS:
            b_sc[step] = [float(e["acc"]) for e in sc.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)]

    aulc_tr = [float(np.mean([b_tr[b][i] for b in BUDGETS])) for i in range(n_s)]
    aulc_sc = [float(np.mean([b_sc[b][i] for b in BUDGETS])) for i in range(n_s)]
    daulc = [aulc_tr[i] - aulc_sc[i] for i in range(n_s)]
    daulc_mean = float(np.mean(daulc))
    t_crit = 2.262 if n_s == 10 else 2.776
    daulc_se = float(np.std(daulc, ddof=1) / math.sqrt(n_s))

    lb_tr = [float(np.mean([b_tr[b][i] for b in (6, 12, 30)])) for i in range(n_s)]
    lb_sc = [float(np.mean([b_sc[b][i] for b in (6, 12, 30)])) for i in range(n_s)]
    lb_daulc = [lb_tr[i] - lb_sc[i] for i in range(n_s)]
    lb_mean = float(np.mean(lb_daulc))
    lb_se = float(np.std(lb_daulc, ddof=1) / math.sqrt(n_s))

    joint = [0.5 * (a1_inf[i] + b60_inf[i]) for i in range(n_s)]
    fgt = [a0_inf[i] - a1_inf[i] for i in range(n_s)]

    return {
        "label": label,
        "pair": pair_id,
        "seeds": seeds,
        "temporal_feature_mode": cfg.temporal_feature_mode,
        "accounting": acct,
        "a0": round(float(np.mean(a0_inf)), 4),
        "a1": round(float(np.mean(a1_inf)), 4),
        "forgetting": round(float(np.mean(fgt)), 4),
        "b60_tr": round(float(np.mean(b60_inf)), 4),
        "b60_sc": round(float(np.mean(b_sc[60])), 4),
        "b_tr": {str(b): round(float(np.mean(b_tr[b])), 4) for b in BUDGETS},
        "b_sc": {str(b): round(float(np.mean(b_sc[b])), 4) for b in BUDGETS},
        "joint": round(float(np.mean(joint)), 4),
        "daulc_mean": round(daulc_mean, 4),
        "daulc_ci95": [round(daulc_mean - t_crit * daulc_se, 4), round(daulc_mean + t_crit * daulc_se, 4)],
        "daulc_pos_seeds": int(sum(1 for x in daulc if x > 0.0)),
        "low_budget_daulc_mean": round(lb_mean, 4),
        "low_budget_ci95_lo": round(lb_mean - t_crit * lb_se, 4),
        "low_budget_pos_seeds": int(sum(1 for x in lb_daulc if x > 0.0)),
        "inf_gap_a": round(float(np.mean([a1_ora[i] - a1_inf[i] for i in range(n_s)])), 4),
        "inf_gap_b": round(float(np.mean([b60_ora[i] - b60_inf[i] for i in range(n_s)])), 4),
        "route_cos_ab": round(float(np.mean(cos_r)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    if OUT_PATH.exists():
        state = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        state = {"results": {}}

    cfgs = build_phase5c2_configs("cpu_float64")
    h_base = dataclasses.replace(cfgs["H_WC_CtxFastSlow"], context_signature_mode="pair_focused", context_infer_temp=0.05)
    g_base = dataclasses.replace(cfgs["G_WC_CtxFastSlow"], context_signature_mode="pair_focused", context_infer_temp=0.05)

    seltag_kw = dict(weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0)
    fp_seltag_kw = dict(weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, weight_fast_clip=1.0)
    dcaap_m_kw = dict(dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)

    jobs: List[Tuple[str, str, List[int], Phase5Config]] = [
        # 1. P2 (10 dev seeds) — verify WP-A dcaap_m does NOT degrade WP-B P2 gains!
        ("WPC_P2_H_SelTag_dcaapM", "P2_Cap7_PartialConflict_Reuse", SEEDS_10, dataclasses.replace(h_base, name="WPC_P2_H_ST_m", **seltag_kw, **dcaap_m_kw)),
        ("WPC_P2_H_FullPlast_SelTag_dcaapM", "P2_Cap7_PartialConflict_Reuse", SEEDS_10, dataclasses.replace(h_base, name="WPC_P2_H_FPST_m", **fp_seltag_kw, **dcaap_m_kw)),
        ("WPC_P2_G_FullPlast_SelTag_dcaapM", "P2_Cap7_PartialConflict_Reuse", SEEDS_10, dataclasses.replace(g_base, name="WPC_P2_G_FPST_m", **fp_seltag_kw, **dcaap_m_kw)),
        # 2. P3H_Dev_L1 (5 dev seeds) — two_window_dend & four_window_dend
        ("WPC_P3H_2w_H_SelTag_static", "P3H_Dev_L1", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3H_2w_ST_s", temporal_feature_mode="two_window_dend", **seltag_kw)),
        ("WPC_P3H_2w_H_SelTag_dcaapM", "P3H_Dev_L1", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3H_2w_ST_m", temporal_feature_mode="two_window_dend", **seltag_kw, **dcaap_m_kw)),
        ("WPC_P3H_2w_H_FullPlast_SelTag_dcaapM", "P3H_Dev_L1", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3H_2w_FPST_m", temporal_feature_mode="two_window_dend", **fp_seltag_kw, **dcaap_m_kw)),
        ("WPC_P3H_4w_H_SelTag_dcaapM", "P3H_Dev_L1", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3H_4w_ST_m", temporal_feature_mode="four_window_dend", **seltag_kw, **dcaap_m_kw)),
        ("WPC_P3H_4w_H_FullPlast_SelTag_dcaapM", "P3H_Dev_L1", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3H_4w_FPST_m", temporal_feature_mode="four_window_dend", **fp_seltag_kw, **dcaap_m_kw)),
        # 3. Original P3 replication (5 dev seeds, two_window_dend)
        ("WPC_P3rep_2w_H_SelTag_dcaapM", "P3_TemporalSequence_OrderTransfer", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3rep_ST_m", temporal_feature_mode="two_window_dend", **seltag_kw, **dcaap_m_kw)),
        ("WPC_P3rep_2w_H_FullPlast_SelTag_dcaapM", "P3_TemporalSequence_OrderTransfer", SEEDS_5, dataclasses.replace(h_base, name="WPC_P3rep_FPST_m", temporal_feature_mode="two_window_dend", **fp_seltag_kw, **dcaap_m_kw)),
    ]

    todo = [j for j in jobs if j[0] not in state["results"]]
    max_w = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"Total WP-C jobs: {len(jobs)} | todo: {len(todo)} | workers: {max_w}", flush=True)
    t_all = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
        futs = {ex.submit(eval_wpc_job, j): j[0] for j in todo}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            state["results"][r["label"]] = r
            OUT_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            n_s = len(r["seeds"])
            print(
                f"  [{r['elapsed_s']:5.1f}s] {r['label']:38s} | A1={r['a1']:.3f} Fgt={r['forgetting']:+.3f} B60={r['b60_tr']:.3f}(sc={r['b60_sc']:.3f}) "
                f"J={r['joint']:.3f} | dAULC={r['daulc_mean']:+.4f} ({r['daulc_pos_seeds']}/{n_s}, CI=[{r['daulc_ci95'][0]:+.4f},{r['daulc_ci95'][1]:+.4f}]) "
                f"| gap=({r['inf_gap_a']:+.3f},{r['inf_gap_b']:+.3f}) cosR={r['route_cos_ab']:.4f}",
                flush=True,
            )

    print(f"\n=== WP-C COMPLETE in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

