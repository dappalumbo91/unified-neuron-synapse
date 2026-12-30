"""Phase 5C.3 WP-B2/B3/B4: Transfer-preserving consolidation sweep on P2 (10 dev seeds).

Seeds: 801-805 + 811-815 ONLY (901-910 strictly locked).
Budgets: 6, 12, 30, 60.
Checkpoints every completed job to docs/validation/V0_8_0_PHASE5C3_WPB_CONSOLIDATION.json.
"""
from __future__ import annotations

import concurrent.futures
import copy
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

SEEDS = [801, 802, 803, 804, 805, 811, 812, 813, 814, 815]
PAIR = "P2_Cap7_PartialConflict_Reuse"
BUDGETS = (6, 12, 30, 60)
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C3_WPB_CONSOLIDATION.json")


def eval_wpb_job(args: Tuple[str, Phase5Config, bool, bool]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, cfg, is_oracle_restore, consolidate_routing_flag = args
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]
    n_s = len(SEEDS)

    ref_net = Phase5TransferNetwork(cfg, init_seeds[0])
    acct = dataclasses.asdict(ref_net.accounting())

    # --- Transfer path (B=10) ---
    net = BatchedPhase5TransferNetwork(cfg, init_seeds)
    for i in range(len(datasets[0]["train_a"])):
        net.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    a0_inf = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)]

    # Snapshot for non-learning oracle restoration control
    snap_a = None
    if is_oracle_restore:
        snap_a = {
            "w": net.w.clone(),
            "ro_W": net.ro_W.copy() if net.ro_W is not None else None,
            "ro_b": net.ro_b.copy() if net.ro_b is not None else None,
            "routing_logits": net.routing_logits.copy() if net.routing_logits is not None else None,
            "ctx_routing_logits": net.ctx_routing_logits.copy() if net.ctx_routing_logits is not None else None,
        }

    if consolidate_routing_flag:
        net.consolidate_routing()
    net.consolidate_weights()

    w_a = net.w_slow.copy() if net.w_slow is not None else net.w.detach().cpu().numpy().copy()
    omega = net.w_omega.copy() if net.w_omega is not None else None
    r_a = net.routing_distribution(np.tile(np.array([1.0, 0.0]), (n_s, 1))).reshape(n_s, -1)

    b_tr: Dict[int, List[float]] = {}
    ctx_hits = np.zeros(n_s, dtype=np.float64)
    for step in range(1, 61):
        outs = net.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        for bi, o in enumerate(outs):
            if int(np.argmax(o["context_state"])) == 1:
                ctx_hits[bi] += 1.0
        if step in BUDGETS:
            b_tr[step] = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)]

    # Evaluate Task B oracle vs inferred at B=60
    b60_ora = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=True)]
    b60_inf = b_tr[60]

    # Evaluate Task A retention (inferred and oracle; for oracle_restore control, restore snap_a)
    if is_oracle_restore and snap_a is not None:
        net.w = snap_a["w"].clone()
        if snap_a["ro_W"] is not None:
            net.ro_W = snap_a["ro_W"].copy()
            net.ro_b = snap_a["ro_b"].copy()
        if snap_a["routing_logits"] is not None:
            net.routing_logits = snap_a["routing_logits"].copy()
        if snap_a["ctx_routing_logits"] is not None:
            net.ctx_routing_logits = snap_a["ctx_routing_logits"].copy()
        a1_inf = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=True)]
        a1_ora = list(a1_inf)
    else:
        a1_inf = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=False)]
        a1_ora = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets], use_oracle_context=True)]

    if net.w_slow is not None:
        w_b_c1 = net.w_slow.copy()
        if net.w_fast is not None:
            w_b_c1 = w_b_c1 + net.w_fast
        if net.w_ctx is not None:
            w_b_c1 = w_b_c1 + net.w_ctx[:, 1, :]
        w_slow_drift = [float(np.linalg.norm(net.w_slow[bi] - net.w_anchor[bi])) for bi in range(n_s)]
    else:
        w_b_c1 = net.w.detach().cpu().numpy().copy()
        w_slow_drift = []
    w_eff_tr_change = [float(np.linalg.norm(w_b_c1[bi] - w_a[bi])) for bi in range(n_s)]

    r_b = net.routing_distribution(np.tile(np.array([1.0, 0.0]), (n_s, 1))).reshape(n_s, -1)
    cos_r = [float(np.dot(r_a[bi], r_b[bi]) / (np.linalg.norm(r_a[bi]) * np.linalg.norm(r_b[bi]) + 1e-12)) for bi in range(n_s)]
    w_ctx0_norm = [float(np.linalg.norm(net.w_ctx[bi, 0])) for bi in range(n_s)] if net.w_ctx is not None else None
    w_ctx1_norm = [float(np.linalg.norm(net.w_ctx[bi, 1])) for bi in range(n_s)] if net.w_ctx is not None else None

    # --- Identical-architecture Scratch path (B=10) ---
    sc = BatchedPhase5TransferNetwork(cfg, init_seeds)
    w_init_sc = sc.w_slow.copy() if sc.w_slow is not None else sc.w.detach().cpu().numpy().copy()
    b_sc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        if step in BUDGETS:
            b_sc[step] = [float(e["acc"]) for e in sc.evaluate_trials_batch([ds["test_b"] for ds in datasets], use_oracle_context=False)]
    w_end_sc = sc.w_slow.copy() if sc.w_slow is not None else sc.w.detach().cpu().numpy().copy()
    w_eff_sc_change = [float(np.linalg.norm(w_end_sc[bi] - w_init_sc[bi])) for bi in range(n_s)]

    aulc_tr = [float(np.mean([b_tr[b][i] for b in BUDGETS])) for i in range(n_s)]
    aulc_sc = [float(np.mean([b_sc[b][i] for b in BUDGETS])) for i in range(n_s)]
    daulc = [aulc_tr[i] - aulc_sc[i] for i in range(n_s)]
    daulc_mean = float(np.mean(daulc))
    daulc_se = float(np.std(daulc, ddof=1) / math.sqrt(n_s))
    daulc_ci95_lo = daulc_mean - 2.262 * daulc_se  # t_{0.975, df=9}
    daulc_ci95_hi = daulc_mean + 2.262 * daulc_se

    # Low-budget dAULC (6, 12, 30) as well
    lb_tr = [float(np.mean([b_tr[b][i] for b in (6, 12, 30)])) for i in range(n_s)]
    lb_sc = [float(np.mean([b_sc[b][i] for b in (6, 12, 30)])) for i in range(n_s)]
    lb_daulc = [lb_tr[i] - lb_sc[i] for i in range(n_s)]
    lb_mean = float(np.mean(lb_daulc))
    lb_se = float(np.std(lb_daulc, ddof=1) / math.sqrt(n_s))
    lb_ci95_lo = lb_mean - 2.262 * lb_se

    joint = [0.5 * (a1_inf[i] + b60_inf[i]) for i in range(n_s)]
    fgt = [a0_inf[i] - a1_inf[i] for i in range(n_s)]
    inf_gap_a = float(np.mean([a1_ora[i] - a1_inf[i] for i in range(n_s)]))
    inf_gap_b = float(np.mean([b60_ora[i] - b60_inf[i] for i in range(n_s)]))

    pos_seeds = int(sum(1 for x in daulc if x > 0.0))
    neg_seeds = int(sum(1 for x in daulc if x < 0.0))
    blocks_transfer = bool(daulc_mean <= 0.0)

    return {
        "label": label,
        "non_learning": bool(is_oracle_restore),
        "accounting": acct,
        "a0": round(float(np.mean(a0_inf)), 4),
        "a1": round(float(np.mean(a1_inf)), 4),
        "forgetting": round(float(np.mean(fgt)), 4),
        "b_tr": {str(b): round(float(np.mean(b_tr[b])), 4) for b in BUDGETS},
        "b_sc": {str(b): round(float(np.mean(b_sc[b])), 4) for b in BUDGETS},
        "joint": round(float(np.mean(joint)), 4),
        "daulc_mean": round(daulc_mean, 4),
        "daulc_ci95": [round(daulc_ci95_lo, 4), round(daulc_ci95_hi, 4)],
        "daulc_pos_seeds": pos_seeds,
        "daulc_neg_seeds": neg_seeds,
        "daulc_per_seed": [round(x, 4) for x in daulc],
        "low_budget_daulc_mean": round(lb_mean, 4),
        "low_budget_ci95_lo": round(lb_ci95_lo, 4),
        "low_budget_pos_seeds": int(sum(1 for x in lb_daulc if x > 0.0)),
        "inf_gap_a": round(inf_gap_a, 4),
        "inf_gap_b": round(inf_gap_b, 4),
        "omega_gt02_frac": round(float(np.mean(omega > 0.2)), 4) if omega is not None else None,
        "w_slow_drift_l2": round(float(np.mean(w_slow_drift)), 4) if w_slow_drift else None,
        "w_ctx0_norm": round(float(np.mean(w_ctx0_norm)), 4) if w_ctx0_norm else None,
        "w_ctx1_norm": round(float(np.mean(w_ctx1_norm)), 4) if w_ctx1_norm else None,
        "plasticity_ratio_tr_over_sc": round(float(np.mean(w_eff_tr_change)) / max(1e-9, float(np.mean(w_eff_sc_change))), 4),
        "ctx_acc_during_b": round(float(np.mean(ctx_hits / 60.0)), 4),
        "route_cos_ab": round(float(np.mean(cos_r)), 4),
        "blocks_transfer": blocks_transfer,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    if OUT_PATH.exists():
        state = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        state = {"pair": PAIR, "seeds": SEEDS, "budgets": list(BUDGETS), "results": {}}

    cfgs = build_phase5c2_configs("cpu_float64")
    g_wc = dataclasses.replace(cfgs["G_WC_CtxFastSlow"], context_signature_mode="pair_focused", context_infer_temp=0.05)
    h_wc = dataclasses.replace(cfgs["H_WC_CtxFastSlow"], context_signature_mode="pair_focused", context_infer_temp=0.05)
    w_only = dataclasses.replace(cfgs["G_WeightOnly_CtxFS"], context_signature_mode="pair_focused", context_infer_temp=0.05)

    jobs: List[Tuple[str, Phase5Config, bool, bool]] = [
        # B3 Controls
        ("CTRL_G_routing_only", cfgs["G_U6_DCaAP_STCConsolidated"], False, True),
        ("CTRL_H_routing_only", cfgs["H_U6_DCaAP_CtxGated_STCConsolidated"], False, True),
        ("CTRL_G_WC_CtxFastSlow_orig", g_wc, False, True),
        ("CTRL_H_WC_CtxFastSlow_orig", h_wc, False, True),
        ("CTRL_weight_only", w_only, False, False),
        ("CTRL_oracle_restoration_NON_LEARNING", cfgs["G_U6_DCaAP_STCConsolidated"], True, True),
        # B2 Individual mechanisms
        ("B2_1_H_selective_tag_q50_p2", dataclasses.replace(h_wc, name="B2_1", weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0), False, True),
        ("B2_2_H_full_plast_ctx", dataclasses.replace(h_wc, name="B2_2H", weight_ctx_full_plasticity=True, weight_fast_clip=1.0), False, True),
        ("B2_2_G_full_plast_ctx", dataclasses.replace(g_wc, name="B2_2G", weight_ctx_full_plasticity=True, weight_fast_clip=1.0), False, True),
        ("B2_3_H_ctx_split075", dataclasses.replace(h_wc, name="B2_3", weight_fast_split=0.75, weight_fast_clip=1.0), False, True),
        ("B2_4_H_soft_routing_cons", dataclasses.replace(h_wc, name="B2_4", routing_cons_damp=0.35, routing_cons_lambda=0.04), False, True),
        ("B2_5_H_delayed_cons_6", dataclasses.replace(h_wc, name="B2_5", weight_cons_delay_trials=6), False, True),
        ("B2_6_H_soft_weight_cons", dataclasses.replace(h_wc, name="B2_6", weight_cons_damp=0.45, weight_cons_lambda=0.04), False, True),
        # B2 Combinations
        ("B2_COMBO_H_FullPlast_SelTag", dataclasses.replace(h_wc, name="B2_CH", weight_ctx_full_plasticity=True, weight_fast_clip=1.0, weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0), False, True),
        ("B2_COMBO_G_FullPlast_SelTag", dataclasses.replace(g_wc, name="B2_CG", weight_ctx_full_plasticity=True, weight_fast_clip=1.0, weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0), False, True),
        ("B2_COMBO_H_FullPlast_SelTag_Delay6", dataclasses.replace(h_wc, name="B2_CHD", weight_ctx_full_plasticity=True, weight_fast_clip=1.0, weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_cons_delay_trials=6), False, True),
    ]

    todo = [j for j in jobs if j[0] not in state["results"]]
    max_w = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"Total WP-B jobs: {len(jobs)} | todo: {len(todo)} | workers: {max_w}", flush=True)
    t_all = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
        futs = {ex.submit(eval_wpb_job, j): j[0] for j in todo}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            state["results"][r["label"]] = r
            OUT_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            tag = " [NON-LEARNING]" if r["non_learning"] else (" [FAIL_BLOCKS_TR]" if r["blocks_transfer"] else "")
            print(
                f"  [{r['elapsed_s']:5.1f}s] {r['label']:36s} | A1={r['a1']:.3f} Fgt={r['forgetting']:+.3f} B60={r['b_tr']['60']:.3f} "
                f"J={r['joint']:.3f} | dAULC={r['daulc_mean']:+.4f} ({r['daulc_pos_seeds']}/10, CI=[{r['daulc_ci95'][0]:+.4f},{r['daulc_ci95'][1]:+.4f}]) "
                f"| lb={r['low_budget_daulc_mean']:+.4f}({r['low_budget_pos_seeds']}/10) | plast={r['plasticity_ratio_tr_over_sc']:.2f} cosR={r['route_cos_ab']:.4f}{tag}",
                flush=True,
            )

    print(f"\n=== WP-B COMPLETE in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()


