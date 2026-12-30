"""Phase 5C.3 WP-A5: Official 2x2 + readout comparison on P3H_Dev_L1 and P3 replication.

Uses exact official Phase 5C.2 hyperparameters:
  - Fixed routing:   routing_mode="fixed_one_per_dendrite", routing_grad_mode="default", lr_routing=0.05
  - Learned routing: routing_mode="learned", routing_grad_mode="combined", lr_routing=0.1,
                     routing_consolidation_mode="stc_tag_capture" (matching G_U6_DCaAP_STCConsolidated)
  - Readout:         lr_readout=0.02, readout_center=True, readout_scale=True
  - Pairs:           "P3H_Dev_L1" and original P3 ("P3_TemporalSequence_OrderTransfer")
  - Seeds:           811-815 ONLY (901-910 strictly locked)
Checkpoints per job to docs/validation/V0_8_0_PHASE5C3_WPA5_NETWORK.json.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [811, 812, 813, 814, 815]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C3_WPA5_NETWORK.json")


def build_cfg(
    label: str,
    dendritic_mode: str,
    routing_kind: str,
    temporal_feature_mode: str,
    kin_kw: Dict[str, Any],
) -> Phase5Config:
    if routing_kind == "fixed":
        r_kw = dict(
            routing_mode="fixed_one_per_dendrite",
            routing_grad_mode="default",
            lr_routing=0.05,
            routing_consolidation_mode="none",
        )
    elif routing_kind == "learned":
        r_kw = dict(
            routing_mode="learned",
            routing_grad_mode="combined",
            lr_routing=0.1,
            routing_consolidation_mode="stc_tag_capture",
        )
    else:
        raise ValueError(routing_kind)
    return Phase5Config(
        name=label,
        dendritic_mode=dendritic_mode,
        temporal_feature_mode=temporal_feature_mode,
        lr_readout=0.02,
        readout_center=True,
        readout_scale=True,
        precision_mode="cpu_float64",
        **r_kw,
        **kin_kw,
    )


def eval_condition_job(job: Tuple[str, str, str, str, str, Dict[str, Any]]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, pair_name, dendritic_mode, routing_kind, temporal_feature_mode, kin_kw = job
    b_budgets = (6, 12, 30, 60)
    t0 = time.time()
    cfg = build_cfg(label, dendritic_mode, routing_kind, temporal_feature_mode, kin_kw)
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset(pair_name, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]

    ref_net = Phase5TransferNetwork(cfg, init_seeds[0])
    acct = ref_net.accounting()

    # Transfer path (B=5)
    net_tr = BatchedPhase5TransferNetwork(cfg, init_seeds)
    n_a = len(datasets[0]["train_a"])
    for i in range(n_a):
        net_tr.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    eval_a0 = net_tr.evaluate_trials_batch([ds["test_a"] for ds in datasets])
    a_before = [float(e["acc"]) for e in eval_a0]

    n_b = max(b_budgets)
    b_curve_tr: Dict[int, List[float]] = {}
    for step in range(1, n_b + 1):
        net_tr.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        if step in b_budgets:
            ev_b = net_tr.evaluate_trials_batch([ds["test_b"] for ds in datasets])
            b_curve_tr[step] = [float(e["acc"]) for e in ev_b]
    ev_a1 = net_tr.evaluate_trials_batch([ds["test_a"] for ds in datasets])
    a_after_60 = [float(e["acc"]) for e in ev_a1]

    # Scratch path (B=5, identical architecture)
    net_sc = BatchedPhase5TransferNetwork(cfg, init_seeds)
    b_curve_sc: Dict[int, List[float]] = {}
    for step in range(1, n_b + 1):
        net_sc.run_trial_batch([ds["train_b"][step - 1] for ds in datasets], learn=True)
        if step in b_budgets:
            ev_b = net_sc.evaluate_trials_batch([ds["test_b"] for ds in datasets])
            b_curve_sc[step] = [float(e["acc"]) for e in ev_b]

    aulc_tr = [float(np.mean([b_curve_tr[b][i] for b in b_budgets])) for i in range(len(SEEDS))]
    aulc_sc = [float(np.mean([b_curve_sc[b][i] for b in b_budgets])) for i in range(len(SEEDS))]
    daulc = [aulc_tr[i] - aulc_sc[i] for i in range(len(SEEDS))]
    joint = [0.5 * (a_after_60[i] + b_curve_tr[60][i]) for i in range(len(SEEDS))]
    fgt = [a_before[i] - a_after_60[i] for i in range(len(SEEDS))]

    return {
        "label": label,
        "pair": pair_name,
        "dendritic_mode": dendritic_mode,
        "routing_kind": routing_kind,
        "routing_mode": cfg.routing_mode,
        "temporal_feature_mode": temporal_feature_mode,
        "kin_kw": kin_kw,
        "accounting": dataclasses.asdict(acct),
        "a_before_mean": round(float(np.mean(a_before)), 4),
        "a_after_mean": round(float(np.mean(a_after_60)), 4),
        "b60_tr_mean": round(float(np.mean(b_curve_tr[60])), 4),
        "b60_sc_mean": round(float(np.mean(b_curve_sc[60])), 4),
        "b_curve_tr_mean": {str(b): round(float(np.mean(b_curve_tr[b])), 4) for b in b_budgets},
        "b_curve_sc_mean": {str(b): round(float(np.mean(b_curve_sc[b])), 4) for b in b_budgets},
        "joint_mean": round(float(np.mean(joint)), 4),
        "forgetting_mean": round(float(np.mean(fgt)), 4),
        "daulc_mean": round(float(np.mean(daulc)), 4),
        "daulc_pos_seeds": int(sum(1 for x in daulc if x > 0.0)),
        "daulc_per_seed": [round(x, 4) for x in daulc],
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    # Start fresh schema v2 (official routing_mode + readout_center/scale)
    if OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        if existing.get("schema_version") == "v2_official_routing":
            state = existing
        else:
            state = {"schema_version": "v2_official_routing", "seeds": SEEDS, "results": {}}
    else:
        state = {"schema_version": "v2_official_routing", "seeds": SEEDS, "results": {}}

    DEND_SPECS = {
        "linear": ("linear", {}),
        "static_dcaap": ("gidon_dcaap", {}),
        "dcaap_m": ("gidon_dcaap", dict(dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)),
        "dcaap_h": ("gidon_dcaap", dict(dcaap_use_h_inactivation=True, dcaap_tau_h_inact_ms=15.0)),
        "dcaap_repol": ("gidon_dcaap", dict(dcaap_use_repol_current=True, dcaap_g_repol_nS=1.0)),
        "dcaap_ref": ("gidon_dcaap", dict(dcaap_use_refractory=True, dcaap_tau_ref_ms=20.0)),
        "dcaap_m_h": ("gidon_dcaap", dict(dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, dcaap_use_h_inactivation=True, dcaap_tau_h_inact_ms=15.0)),
        "dcaap_all4": ("gidon_dcaap", dict(dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0, dcaap_use_h_inactivation=True, dcaap_tau_h_inact_ms=15.0, dcaap_use_repol_current=True, dcaap_g_repol_nS=1.0, dcaap_use_refractory=True, dcaap_tau_ref_ms=20.0)),
    }

    jobs: List[Tuple[str, str, str, str, str, Dict[str, Any]]] = []
    # Part 1: 2x2 on P3H_Dev_L1 (two_window_dend)
    for dname in ("linear", "static_dcaap", "dcaap_m", "dcaap_m_h", "dcaap_all4"):
        dmode, kw = DEND_SPECS[dname]
        for rkind in ("fixed", "learned"):
            rshort = "fix" if rkind == "fixed" else "lrn"
            jobs.append((f"P3H_2w_{dname}_{rshort}", "P3H_Dev_L1", dmode, rkind, "two_window_dend", kw))
    for dname in ("dcaap_h", "dcaap_repol", "dcaap_ref"):
        dmode, kw = DEND_SPECS[dname]
        jobs.append((f"P3H_2w_{dname}_lrn", "P3H_Dev_L1", dmode, "learned", "two_window_dend", kw))

    # Part 2: Readout comparison (peak_only, time_to_peak, four_window_dend) on P3H_Dev_L1 learned
    for tfm in ("peak_only", "time_to_peak", "four_window_dend"):
        tshort = {"peak_only": "pk", "time_to_peak": "ttp", "four_window_dend": "4w"}[tfm]
        for dname in ("linear", "static_dcaap", "dcaap_m", "dcaap_m_h", "dcaap_all4"):
            dmode, kw = DEND_SPECS[dname]
            jobs.append((f"P3H_{tshort}_{dname}_lrn", "P3H_Dev_L1", dmode, "learned", tfm, kw))

    # Part 3: Original P3 replication (P3_TemporalSequence_OrderTransfer, two_window_dend, learned)
    for dname in ("linear", "static_dcaap", "dcaap_m", "dcaap_m_h", "dcaap_all4"):
        dmode, kw = DEND_SPECS[dname]
        jobs.append((f"P3rep_2w_{dname}_lrn", "P3_TemporalSequence_OrderTransfer", dmode, "learned", "two_window_dend", kw))

    todo = [j for j in jobs if j[0] not in state["results"]]
    max_w = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"Total WP-A5 v2 jobs: {len(jobs)} | todo: {len(todo)} | workers: {max_w}", flush=True)
    t_all = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
        futs = {ex.submit(eval_condition_job, j): j[0] for j in todo}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            state["results"][res["label"]] = res
            OUT_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [DONE {res['elapsed_s']:5.1f}s] {res['label']:26s} | A0={res['a_before_mean']:.3f} A1={res['a_after_mean']:.3f} "
                f"B60={res['b60_tr_mean']:.3f} (sc={res['b60_sc_mean']:.3f}) | J={res['joint_mean']:.3f} "
                f"dAULC={res['daulc_mean']:+.3f} ({res['daulc_pos_seeds']}/5) | P={res['accounting']['stored_trainable_params']} S={res['accounting']['extra_state_scalars']} E={res['accounting'].get('num_edges', res['accounting'].get('total_edges', -1))}",
                flush=True,
            )

    print(f"\n=== WP-A5 v2 COMPLETE in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()


