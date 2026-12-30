"""Phase 5C.5 WP1: Evaluation-state isolation across 15 dev seeds on P2.

Runs all 12 canonical P2 candidates and controls (pair_focused, temp=0.05, weight_fast_clip=1.0
for full-plasticity variants) across dev seeds 801-805, 811-815, 821-825 under:
  1. Independent mode (PRIMARY retention measure): every branch forks the identical
     post-training snapshot (snapshot SHA-256 verified before each branch).
  2. Continuous-stream mode: B_inferred -> A_inferred -> B_inferred preserving context_state.
  3. Oracle mode: isolated oracle clone for A and B upper bounds.
  4. Historical 5C.3 compatibility stream: B60_oracle -> A_post_inferred -> A_post_oracle.

Confirmation seeds 901-910 remain strictly locked and untouched.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.eval_isolation import (
    EvaluationBranchSpec,
    capture_network_snapshot,
    evaluate_continuous_stream,
    evaluate_historical_5c3_compat,
    evaluate_independent,
    evaluate_oracle,
)
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, generate_pair_dataset
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS_OLD = [801, 802, 803, 804, 805, 811, 812, 813, 814, 815]
SEEDS_NEW = [821, 822, 823, 824, 825]
SEEDS15 = SEEDS_OLD + SEEDS_NEW
BUDGETS = [6, 12, 30, 60]
LOW = [6, 12, 30]
PAIR = "P2_Cap7_PartialConflict_Reuse"
CANON = dict(context_signature_mode="pair_focused", context_infer_temp=0.05)
OUT = Path("docs/validation/V0_8_0_PHASE5C5_WP1_EVAL_ISOLATION.json")
TCRIT = {4: 2.7764, 9: 2.2622, 14: 2.1448}


def ci95(v: List[float]) -> List[float]:
    n = len(v)
    m = float(np.mean(v))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(v, ddof=1)) / math.sqrt(n)
    t = TCRIT.get(n - 1, 1.96)
    return [round(m - t * se, 4), round(m + t * se, 4)]


def agg(per: Dict[int, Dict[str, float]], seeds: List[int]) -> Dict[str, Any]:
    g = lambda k: [per[s][k] for s in seeds]
    fg = g("Fgt_indep")
    fg_hist = g("Fgt_hist5c3")
    fg_stream = g("Fgt_stream")
    da = g("dAULC")
    lb = g("low_budget_dAULC")
    return {
        "n": len(seeds),
        "Joint_indep": round(float(np.mean(g("Joint_indep"))), 4),
        "A_pre": round(float(np.mean(g("A_pre"))), 4),
        "A_post_indep": round(float(np.mean(g("A_post_indep"))), 4),
        "Fgt_indep": round(float(np.mean(fg)), 4),
        "Fgt_indep_sd": round(float(np.std(fg, ddof=1)), 4) if len(fg) > 1 else 0.0,
        "Fgt_indep_ci95": ci95(fg),
        "Fgt_indep_max": round(float(np.max(fg)), 4),
        "seeds_Fgt_indep_gt_0.030": int(sum(1 for x in fg if x > 0.030 + 1e-12)),
        "A_post_stream": round(float(np.mean(g("A_post_stream"))), 4),
        "Fgt_stream": round(float(np.mean(fg_stream)), 4),
        "seeds_Fgt_stream_gt_0.030": int(sum(1 for x in fg_stream if x > 0.030 + 1e-12)),
        "A_post_hist5c3": round(float(np.mean(g("A_post_hist5c3"))), 4),
        "Fgt_hist5c3": round(float(np.mean(fg_hist)), 4),
        "B60_indep": round(float(np.mean(g("B60_indep"))), 4),
        "B60_oracle": round(float(np.mean(g("B60_oracle"))), 4),
        "A_post_oracle": round(float(np.mean(g("A_post_oracle"))), 4),
        "infGap_A_indep": round(float(np.mean(g("infGap_A_indep"))), 4),
        "infGap_B_indep": round(float(np.mean(g("infGap_B_indep"))), 4),
        "ctx_id_acc_A_indep": round(float(np.mean(g("ctx_id_acc_A_indep"))), 4),
        "ctx_id_acc_B_indep": round(float(np.mean(g("ctx_id_acc_B_indep"))), 4),
        "dAULC": round(float(np.mean(da)), 4),
        "dAULC_ci95": ci95(da),
        "dAULC_pos": f"{sum(1 for x in da if x > 0)}/{len(seeds)}",
        "low_budget_dAULC": round(float(np.mean(lb)), 4),
        "low_budget_ci95": ci95(lb),
        "max_abs_diff_indep_vs_hist5c3_A": round(float(np.max(np.abs(np.array(g("A_post_indep")) - np.array(g("A_post_hist5c3"))))), 6),
        "max_abs_diff_indep_vs_stream_A": round(float(np.max(np.abs(np.array(g("A_post_indep")) - np.array(g("A_post_stream"))))), 6),
    }


def eval_job(args):
    label, cfg = args
    torch.set_num_threads(1)
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS15]
    ds = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init = [sb.model_init_seed for sb in bundles]
    test_a = [d["test_a"] for d in ds]
    test_b = [d["test_b"] for d in ds]

    n = BatchedPhase5TransferNetwork(cfg, init)
    for i in range(len(ds[0]["train_a"])):
        n.run_trial_batch([d["train_a"][i] for d in ds], learn=True)
    snap_a = capture_network_snapshot(n)
    a0_out = evaluate_independent(n, [EvaluationBranchSpec("A_pre", test_a, use_oracle_context=False)], snapshot=snap_a)
    a0 = [float(e["acc"]) for e in a0_out["results"]["A_pre"]]

    n.consolidate_routing()
    n.consolidate_weights()

    btr: Dict[int, List[float]] = {}
    for step in range(1, 61):
        n.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            snap_step = capture_network_snapshot(n)
            ev = evaluate_independent(n, [EvaluationBranchSpec(f"B{step}", test_b, use_oracle_context=False)], snapshot=snap_step)
            btr[step] = [float(e["acc"]) for e in ev["results"][f"B{step}"]]

    # Pure post-training snapshot after 60 Task B trials
    snap_post = capture_network_snapshot(n)

    # Mode 1: Independent evaluation (primary)
    indep = evaluate_independent(
        n,
        [
            EvaluationBranchSpec("A_post_inferred", test_a, use_oracle_context=False),
            EvaluationBranchSpec("B60_inferred", test_b, use_oracle_context=False),
        ],
        snapshot=snap_post,
    )
    # Mode 3: Oracle evaluation (isolated)
    ora_a = evaluate_oracle(n, "A_post_oracle", test_a, snapshot=snap_post)
    ora_b = evaluate_oracle(n, "B60_oracle", test_b, snapshot=snap_post)
    # Mode 2: Continuous-stream evaluation (B -> A -> B)
    stream = evaluate_continuous_stream(
        n,
        [
            EvaluationBranchSpec("B_inf_1", test_b, use_oracle_context=False),
            EvaluationBranchSpec("A_inf_after_B", test_a, use_oracle_context=False),
            EvaluationBranchSpec("B_inf_after_A", test_b, use_oracle_context=False),
        ],
        snapshot=snap_post,
        restore_after=True,
    )
    # Historical 5C.3 compatibility order
    hist = evaluate_historical_5c3_compat(n, test_b, test_a, snapshot=snap_post)

    # Identical-architecture scratch control
    sc = BatchedPhase5TransferNetwork(cfg, init)
    bsc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            snap_sc = capture_network_snapshot(sc)
            ev = evaluate_independent(sc, [EvaluationBranchSpec(f"Bsc{step}", test_b, use_oracle_context=False)], snapshot=snap_sc)
            bsc[step] = [float(e["acc"]) for e in ev["results"][f"Bsc{step}"]]

    per: Dict[int, Dict[str, float]] = {}
    for i, s in enumerate(SEEDS15):
        a1_ind = float(indep["results"]["A_post_inferred"][i]["acc"])
        b60_ind = float(indep["results"]["B60_inferred"][i]["acc"])
        a1_ora = float(ora_a["result"][i]["acc"])
        b60_ora = float(ora_b["result"][i]["acc"])
        a1_str = float(stream["results"]["A_inf_after_B"][i]["acc"])
        a1_hist = float(hist["results"]["A_post_inferred"][i]["acc"])
        da = float(np.mean([btr[b][i] for b in BUDGETS])) - float(np.mean([bsc[b][i] for b in BUDGETS]))
        lb = float(np.mean([btr[b][i] for b in LOW])) - float(np.mean([bsc[b][i] for b in LOW]))
        per[s] = {
            "A_pre": a0[i],
            "A_post_indep": a1_ind,
            "Fgt_indep": a0[i] - a1_ind,
            "B60_indep": b60_ind,
            "Joint_indep": 0.5 * (a1_ind + b60_ind),
            "A_post_oracle": a1_ora,
            "B60_oracle": b60_ora,
            "infGap_A_indep": a1_ora - a1_ind,
            "infGap_B_indep": b60_ora - b60_ind,
            "ctx_id_acc_A_indep": float(indep["results"]["A_post_inferred"][i]["context_id_acc"]),
            "ctx_id_acc_B_indep": float(indep["results"]["B60_inferred"][i]["context_id_acc"]),
            "A_post_stream": a1_str,
            "Fgt_stream": a0[i] - a1_str,
            "B_after_A_stream": float(stream["results"]["B_inf_after_A"][i]["acc"]),
            "A_post_hist5c3": a1_hist,
            "Fgt_hist5c3": a0[i] - a1_hist,
            "dAULC": da,
            "low_budget_dAULC": lb,
        }

    decl = {
        k: getattr(cfg, k)
        for k in (
            "context_signature_mode",
            "context_infer_temp",
            "weight_consolidation_mode",
            "routing_context_gating",
            "weight_tag_quantile_floor",
            "weight_tag_sharpen_power",
            "weight_ctx_full_plasticity",
            "weight_fast_clip",
            "weight_shared_knowledge_mode",
            "dcaap_use_m_kinetics",
            "dcaap_tau_m_ms",
        )
    }
    return {
        "label": label,
        "declared_config": decl,
        "post_training_snapshot_sha256": snap_post.state_sha256,
        "independent_audit": indep["branch_audit"],
        "stream_sequence_log": stream["sequence_log"],
        "all15": agg(per, SEEDS15),
        "old10": agg(per, SEEDS_OLD),
        "fresh5": agg(per, SEEDS_NEW),
        "per_seed": {str(s): {k: round(v, 4) for k, v in per[s].items()} for s in SEEDS15},
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    h = dataclasses.replace(cfgs["H_WC_CtxFastSlow"], **CANON)
    g_wc = dataclasses.replace(cfgs["G_WeightOnly_CtxFS"], **CANON)
    h_ro = dataclasses.replace(cfgs["H_U6_DCaAP_CtxGated_STCConsolidated"], **CANON)
    h_fs = dataclasses.replace(cfgs["H_WC_FastSlow"], **CANON)
    g_ro = dataclasses.replace(cfgs["G_U6_DCaAP_STCConsolidated"], **CANON)
    st = dict(weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0)
    fp = dict(weight_ctx_full_plasticity=True, weight_fast_clip=1.0)
    m = dict(dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)
    skb = dict(weight_shared_knowledge_mode=True)
    R = lambda base, name, **kw: dataclasses.replace(base, name=name, **kw)

    jobs = [
        ("B2_1_H_selective_tag_q50_p2", R(h, "B2_1", **st)),
        ("H_FullPlast_SelTag_dcaapM", R(h, "H_fp_st_m", **st, **fp, **m)),
        ("H_FullPlast_SelTag", R(h, "H_fp_st", **st, **fp)),
        ("H_WC_CtxFastSlow_existing", R(h, "H_ctxfs")),
        ("H_SharedKB_SelTag", R(h, "H_skb_st", **st, **skb)),
        ("H_SharedKB_FullPlast_SelTag", R(h, "H_skb_fp_st", **st, **fp, **skb)),
        ("H_SharedKB_SelTag_dcaapM", R(h, "H_skb_st_m", **st, **skb, **m)),
        ("H_SharedKB_FullPlast_dcaapM", R(h, "H_skb_fp_m", **st, **fp, **skb, **m)),
        ("H_routing_only", R(h_ro, "H_ro")),
        ("G_routing_only", R(g_ro, "G_ro")),
        ("G_WeightOnly_CtxFS", R(g_wc, "G_wonly")),
        ("H_WC_FastSlow_nonctx", R(h_fs, "H_fs")),
    ]

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(eval_job, jobs))
    by = {r["label"]: r for r in rows}

    payload = {
        "phase": "Phase 5C.5 WP1 — Evaluation-State Isolation",
        "primary_retention_mode": "independent",
        "canonical_context_settings": CANON,
        "pair": PAIR,
        "seeds_old": SEEDS_OLD,
        "seeds_new": SEEDS_NEW,
        "locked_seeds": "901-910 untouched",
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "backend": "cpu_float64",
        },
        "results": by,
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"WP1 done in {time.time()-t0:.1f}s")
    print("Label | J_ind Fgt_ind (sd, >0.03) | Fgt_stream | Fgt_hist5c3 | fresh5 Fgt_ind | dAULC [CI] pos")
    for lab, _ in jobs:
        a = by[lab]["all15"]
        f = by[lab]["fresh5"]
        print(
            f"{lab:30s} | {a['Joint_indep']:.4f} {a['Fgt_indep']:+.4f} ({a['Fgt_indep_sd']:.4f}, {a['seeds_Fgt_indep_gt_0.030']}/15) "
            f"| {a['Fgt_stream']:+.4f} | {a['Fgt_hist5c3']:+.4f} | {f['Fgt_indep']:+.4f} | {a['dAULC']:+.4f} {a['dAULC_ci95']} {a['dAULC_pos']}"
        )


if __name__ == "__main__":
    main()
