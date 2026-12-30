"""Phase 5C.3 WP-B1: Batched quantitative diagnosis of why CtxFastSlow kills P2 positive transfer.

Uses BatchedPhase5TransferNetwork (cpu_float64, ProcessPoolExecutor) on P2_Cap7_PartialConflict_Reuse
(dev seeds 801-805; 901-910 strictly locked). Traces:
  - Fast vs slow weight updates, w_ctx saturation/clipping, effective plasticity ratio (Transfer vs Scratch)
  - Synaptic tags (w_omega distribution)
  - Protected vs unprotected synapses
  - Context inference & routing drift
  - Zero-shot (B=0) and low-budget (B=6, 12, 30, 60) Task B learning vs Scratch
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
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [801, 802, 803, 804, 805]
PAIR = "P2_Cap7_PartialConflict_Reuse"


def diagnose_one(args: Tuple[str, Phase5Config]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, cfg = args
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]
    budgets = (6, 12, 30, 60)

    # --- Transfer path (B=5) ---
    net = BatchedPhase5TransferNetwork(cfg, init_seeds)
    for i in range(len(datasets[0]["train_a"])):
        net.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    a0 = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets])]

    # Exact Phase 5C.2 task-boundary consolidation
    net.consolidate_routing()
    net.consolidate_weights()

    # Snapshot after A
    w_a = net.w_slow.copy() if net.w_slow is not None else net.w.detach().cpu().numpy().copy()
    omega = net.w_omega.copy() if net.w_omega is not None else None
    r_a = net.routing_distribution(np.tile(np.array([1.0, 0.0]), (len(SEEDS), 1))).reshape(len(SEEDS), -1)

    # Zero-shot Task B (before any Task B plasticity!)
    b0 = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_b"] for ds in datasets])]

    b_tr: Dict[int, List[float]] = {}
    ctx_hits = np.zeros(len(SEEDS), dtype=np.float64)
    for step in range(1, 61):
        outs = net.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        for bi, o in enumerate(outs):
            if int(np.argmax(o["context_state"])) == 1:
                ctx_hits[bi] += 1.0
        if step in budgets:
            b_tr[step] = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_b"] for ds in datasets])]
    a1 = [float(e["acc"]) for e in net.evaluate_trials_batch([ds["test_a"] for ds in datasets])]

    # Effective weights after B for context 1 vs after A
    if net.w_slow is not None:
        w_b_c1 = net.w_slow.copy()
        if net.w_fast is not None:
            w_b_c1 = w_b_c1 + net.w_fast
        if net.w_ctx is not None:
            w_b_c1 = w_b_c1 + net.w_ctx[:, 1, :]
        w_slow_drift = [float(np.linalg.norm(net.w_slow[bi] - net.w_anchor[bi])) for bi in range(len(SEEDS))]
    else:
        w_b_c1 = net.w.detach().cpu().numpy().copy()
        w_slow_drift = []
    w_eff_tr_change = [float(np.linalg.norm(w_b_c1[bi] - w_a[bi])) for bi in range(len(SEEDS))]

    r_b = net.routing_distribution(np.tile(np.array([1.0, 0.0]), (len(SEEDS), 1))).reshape(len(SEEDS), -1)
    cos_r = [float(np.dot(r_a[bi], r_b[bi]) / (np.linalg.norm(r_a[bi]) * np.linalg.norm(r_b[bi]) + 1e-12)) for bi in range(len(SEEDS))]

    w_ctx0_norm = [float(np.linalg.norm(net.w_ctx[bi, 0])) for bi in range(len(SEEDS))] if net.w_ctx is not None else None
    w_ctx1_norm = [float(np.linalg.norm(net.w_ctx[bi, 1])) for bi in range(len(SEEDS))] if net.w_ctx is not None else None
    fclip = float(cfg.weight_fast_clip)
    w_ctx1_clip = [float(np.mean(np.abs(net.w_ctx[bi, 1]) >= fclip - 1e-6)) for bi in range(len(SEEDS))] if net.w_ctx is not None else None

    # --- Identical Scratch path (B=5) ---
    sc = BatchedPhase5TransferNetwork(cfg, init_seeds)
    w_init_sc = sc.w_slow.copy() if sc.w_slow is not None else sc.w.detach().cpu().numpy().copy()
    b_sc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        if step in budgets:
            b_sc[step] = [float(e["acc"]) for e in sc.evaluate_trials_batch([ds["test_b"] for ds in datasets])]
    w_end_sc = sc.w_slow.copy() if sc.w_slow is not None else sc.w.detach().cpu().numpy().copy()
    w_eff_sc_change = [float(np.linalg.norm(w_end_sc[bi] - w_init_sc[bi])) for bi in range(len(SEEDS))]

    aulc_tr = [float(np.mean([b_tr[b][i] for b in budgets])) for i in range(len(SEEDS))]
    aulc_sc = [float(np.mean([b_sc[b][i] for b in budgets])) for i in range(len(SEEDS))]
    daulc = [aulc_tr[i] - aulc_sc[i] for i in range(len(SEEDS))]
    joint = [0.5 * (a1[i] + b_tr[60][i]) for i in range(len(SEEDS))]
    fgt = [a0[i] - a1[i] for i in range(len(SEEDS))]

    return {
        "label": label,
        "a0": round(float(np.mean(a0)), 4),
        "a1": round(float(np.mean(a1)), 4),
        "forgetting": round(float(np.mean(fgt)), 4),
        "b0_zeroshot": round(float(np.mean(b0)), 4),
        "b_tr": {str(b): round(float(np.mean(b_tr[b])), 4) for b in budgets},
        "b_sc": {str(b): round(float(np.mean(b_sc[b])), 4) for b in budgets},
        "joint": round(float(np.mean(joint)), 4),
        "daulc": round(float(np.mean(daulc)), 4),
        "daulc_pos": int(sum(1 for x in daulc if x > 0.0)),
        "daulc_seeds": [round(x, 4) for x in daulc],
        "omega_mean": round(float(np.mean(omega)), 4) if omega is not None else None,
        "omega_gt02_frac": round(float(np.mean(omega > 0.2)), 4) if omega is not None else None,
        "omega_gt05_frac": round(float(np.mean(omega > 0.5)), 4) if omega is not None else None,
        "w_slow_drift_l2": round(float(np.mean(w_slow_drift)), 4) if w_slow_drift else None,
        "w_ctx0_norm": round(float(np.mean(w_ctx0_norm)), 4) if w_ctx0_norm else None,
        "w_ctx1_norm": round(float(np.mean(w_ctx1_norm)), 4) if w_ctx1_norm else None,
        "w_ctx1_clip_frac": round(float(np.mean(w_ctx1_clip)), 4) if w_ctx1_clip else None,
        "w_eff_tr_change_l2": round(float(np.mean(w_eff_tr_change)), 4),
        "w_eff_sc_change_l2": round(float(np.mean(w_eff_sc_change)), 4),
        "plasticity_ratio_tr_over_sc": round(float(np.mean(w_eff_tr_change)) / max(1e-9, float(np.mean(w_eff_sc_change))), 4),
        "ctx_acc_during_b": round(float(np.mean(ctx_hits / 60.0)), 4),
        "route_cos_ab": round(float(np.mean(cos_r)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    targets = [
        ("G_routing_only", cfgs["G_U6_DCaAP_STCConsolidated"]),
        ("H_routing_only", cfgs["H_U6_DCaAP_CtxGated_STCConsolidated"]),
        (
            "G_WC_CtxFastSlow_PairT005",
            dataclasses.replace(
                cfgs["G_WC_CtxFastSlow"],
                context_signature_mode="pair_focused",
                context_infer_temp=0.05,
            ),
        ),
        (
            "H_WC_CtxFastSlow_PairT005",
            dataclasses.replace(
                cfgs["H_WC_CtxFastSlow"],
                context_signature_mode="pair_focused",
                context_infer_temp=0.05,
            ),
        ),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(diagnose_one, targets))
    for r in rows:
        print(
            f"{r['label']:26s} | A0={r['a0']:.3f} A1={r['a1']:.3f} Fgt={r['forgetting']:+.3f} | "
            f"B0={r['b0_zeroshot']:.3f} B_tr={list(r['b_tr'].values())} vs B_sc={list(r['b_sc'].values())} | "
            f"J={r['joint']:.3f} dAULC={r['daulc']:+.4f}({r['daulc_pos']}/5) | "
            f"plast={r['plasticity_ratio_tr_over_sc']:.3f} (tr={r['w_eff_tr_change_l2']:.3f} sc={r['w_eff_sc_change_l2']:.3f}) | "
            f"w_om>0.2={r['omega_gt02_frac']} ctx1_clip={r['w_ctx1_clip_frac']} ctxB={r['ctx_acc_during_b']:.3f} cosR={r['route_cos_ab']:.4f}",
            flush=True,
        )
    out = Path("docs/validation/V0_8_0_PHASE5C3_WPB1_DIAG.json")
    out.write_text(json.dumps({"pair": PAIR, "seeds": SEEDS, "diagnostics": rows}, indent=2) + "\n", encoding="utf-8")
    print("Saved", out)


if __name__ == "__main__":
    main()

