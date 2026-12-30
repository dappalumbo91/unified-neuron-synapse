"""Phase 5C.4 correction: canonical-protocol rerun of P2 (WP3) and combined-architecture (WP4) comparisons.

Canonical protocol = Phase 5C.3 WP-B protocol for B2_1_H_selective_tag_q50_p2:
  context_signature_mode="pair_focused", context_infer_temp=0.05 (explicit),
  evaluation order: A_pre(inferred) -> consolidate -> Task B budgets (inferred) -> B60 oracle
  -> A_post inferred -> A_post oracle.  (5C.4 had evaluated A_post inferred BEFORE B60 oracle;
  the context EMA carries across evaluate_trials_batch calls, so the order changes A_post.)
Full-plasticity variants additionally restore weight_fast_clip=1.0 as in 5C.3 (5C.4 left the 0.5 default).
Dev seeds 801-805, 811-815, 821-825. Seeds 901-910 locked and not used.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import Phase5TransferNetwork, SeedBundle, generate_pair_dataset
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS_OLD = [801, 802, 803, 804, 805, 811, 812, 813, 814, 815]
SEEDS_NEW = [821, 822, 823, 824, 825]
SEEDS15 = SEEDS_OLD + SEEDS_NEW
BUDGETS = [6, 12, 30, 60]
LOW = [6, 12, 30]
CANON = dict(context_signature_mode="pair_focused", context_infer_temp=0.05)
OUT = Path("docs/validation/V0_8_0_PHASE5C4_CORRECTION_RESULTS.json")
TCRIT = {4: 2.7764, 9: 2.2622, 14: 2.1448}


def ci95(v: List[float]) -> List[float]:
    n = len(v)
    m = float(np.mean(v))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(v, ddof=1)) / math.sqrt(n)
    t = TCRIT.get(n - 1, 1.96)
    return [round(m - t * se, 4), round(m + t * se, 4)]


def run_protocol(cfg, pair: str, seeds: List[int]) -> Dict[int, Dict[str, float]]:
    torch.set_num_threads(1)
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(pair, sb) for sb in bundles]
    init = [sb.model_init_seed for sb in bundles]
    n = BatchedPhase5TransferNetwork(cfg, init)
    for i in range(len(ds[0]["train_a"])):
        n.run_trial_batch([d["train_a"][i] for d in ds], learn=True)
    a0e = n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    a0 = [float(e["acc"]) for e in a0e]
    n.consolidate_routing()
    n.consolidate_weights()
    om = n.w_omega.copy() if n.w_omega is not None else None
    btr: Dict[int, List[float]] = {}
    bctx: Dict[int, List[float]] = {}
    for step in range(1, 61):
        n.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            ev = n.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)
            btr[step] = [float(e["acc"]) for e in ev]
            bctx[step] = [float(e["context_id_acc"]) for e in ev]
    # canonical 5C.3 order
    bora = n.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)
    a1e = n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    a1o = n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)
    a1 = [float(e["acc"]) for e in a1e]
    wctx_untag = [0.0] * len(seeds)
    prot = [0.0] * len(seeds)
    if om is not None:
        for i in range(len(seeds)):
            pm = om[i] > 0.1
            prot[i] = float(np.mean(pm))
            if n.w_ctx is not None and np.any(~pm):
                wctx_untag[i] = float(np.mean(np.abs(n.w_ctx[i][:, ~pm])))
    sc = BatchedPhase5TransferNetwork(cfg, init)
    bsc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            ev = sc.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)
            bsc[step] = [float(e["acc"]) for e in ev]
    out = {}
    for i, s in enumerate(seeds):
        da = float(np.mean([btr[b][i] for b in BUDGETS])) - float(np.mean([bsc[b][i] for b in BUDGETS]))
        lb = float(np.mean([btr[b][i] for b in LOW])) - float(np.mean([bsc[b][i] for b in LOW]))
        out[s] = {
            "A_pre": a0[i], "A_post": a1[i], "Fgt": a0[i] - a1[i],
            "B60": btr[60][i], "B60_scratch": bsc[60][i],
            "Joint": 0.5 * (a1[i] + btr[60][i]),
            "dAULC": da, "low_budget_dAULC": lb,
            "infGap_A": float(a1o[i]["acc"]) - a1[i],
            "infGap_B": float(bora[i]["acc"]) - btr[60][i],
            "ctx_id_acc_A_post": float(a1e[i]["context_id_acc"]),
            "ctx_id_acc_B60": bctx[60][i],
            "curve": {str(b): btr[b][i] for b in BUDGETS},
            "curve_scratch": {str(b): bsc[b][i] for b in BUDGETS},
            "prot_frac": prot[i], "wctx_untagged": wctx_untag[i],
        }
    return out


def agg(per: Dict[int, Dict[str, float]], seeds: List[int]) -> Dict[str, Any]:
    g = lambda k: [per[s][k] for s in seeds]
    da = g("dAULC"); lb = g("low_budget_dAULC"); fg = g("Fgt")
    return {
        "n": len(seeds),
        "Joint": round(float(np.mean(g("Joint"))), 4),
        "A_pre": round(float(np.mean(g("A_pre"))), 4),
        "A_post": round(float(np.mean(g("A_post"))), 4),
        "Fgt": round(float(np.mean(fg)), 4),
        "Fgt_sd": round(float(np.std(fg, ddof=1)), 4) if len(fg) > 1 else 0.0,
        "Fgt_ci95": ci95(fg),
        "Fgt_max": round(float(np.max(fg)), 4),
        "seeds_Fgt_gt_0.030": int(sum(1 for x in fg if x > 0.030 + 1e-12)),
        "B60": round(float(np.mean(g("B60"))), 4),
        "B60_scratch": round(float(np.mean(g("B60_scratch"))), 4),
        "dAULC": round(float(np.mean(da)), 4),
        "dAULC_sd": round(float(np.std(da, ddof=1)), 4) if len(da) > 1 else 0.0,
        "dAULC_ci95": ci95(da),
        "dAULC_pos": f"{sum(1 for x in da if x > 0)}/{len(seeds)}",
        "dAULC_neg": int(sum(1 for x in da if x < 0)),
        "dAULC_worst": round(float(np.min(da)), 4),
        "low_budget_dAULC": round(float(np.mean(lb)), 4),
        "low_budget_ci95": ci95(lb),
        "low_budget_pos": f"{sum(1 for x in lb if x > 0)}/{len(seeds)}",
        "infGap_A": round(float(np.mean(g("infGap_A"))), 4),
        "infGap_B": round(float(np.mean(g("infGap_B"))), 4),
        "ctx_id_acc_A_post": round(float(np.mean(g("ctx_id_acc_A_post"))), 4),
        "ctx_id_acc_B60": round(float(np.mean(g("ctx_id_acc_B60"))), 4),
        "curve": {str(b): round(float(np.mean([per[s]["curve"][str(b)] for s in seeds])), 4) for b in BUDGETS},
        "curve_scratch": {str(b): round(float(np.mean([per[s]["curve_scratch"][str(b)] for s in seeds])), 4) for b in BUDGETS},
        "prot_frac": round(float(np.mean(g("prot_frac"))), 4),
        "wctx_untagged": round(float(np.mean(g("wctx_untagged"))), 5),
    }


def job(args):
    label, pair, cfg, seeds, group = args
    t0 = time.time()
    per = run_protocol(cfg, pair, seeds)
    decl = {k: getattr(cfg, k) for k in [
        "routing_mode", "dendritic_mode", "dcaap_use_m_kinetics", "dcaap_tau_m_ms", "temporal_feature_mode",
        "context_signature_mode", "context_infer_temp", "weight_consolidation_mode", "routing_context_gating",
        "weight_tag_quantile_floor", "weight_tag_sharpen_power", "weight_ctx_full_plasticity", "weight_fast_clip",
        "weight_shared_knowledge_mode", "routing_freeze_first_n_trials", "readout_mode"]}
    acct = dataclasses.asdict(Phase5TransferNetwork(cfg, seeds[0]).accounting())
    return {"label": label, "pair": pair, "group": group, "seeds": seeds, "declared_config": decl,
            "per_seed": {str(s): {k: (round(v, 4) if isinstance(v, float) else v) for k, v in per[s].items()} for s in seeds},
            "_per": per, "accounting": acct, "elapsed_s": round(time.time() - t0, 2)}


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
    P2 = "P2_Cap7_PartialConflict_Reuse"
    P3H = "P3H_Dev_L1"
    R = lambda base, name, **kw: dataclasses.replace(base, name=name, **kw)

    jobs = []
    p2_defs = [
        ("B2_1_H_selective_tag_q50_p2", R(h, "B2_1", **st)),
        ("H_routing_only", R(h_ro, "H_ro")),
        ("H_WC_CtxFastSlow_existing", R(h, "H_ctxfs")),
        ("H_FullPlast_SelTag", R(h, "H_fp_st", **st, **fp)),
        ("H_FullPlast_SelTag_dcaapM", R(h, "H_fp_st_m", **st, **fp, **m)),
        ("H_SharedKB_SelTag", R(h, "H_skb_st", **st, **skb)),
        ("H_SharedKB_FullPlast_SelTag", R(h, "H_skb_fp_st", **st, **fp, **skb)),
        ("H_SharedKB_SelTag_dcaapM", R(h, "H_skb_st_m", **st, **skb, **m)),
        ("H_SharedKB_FullPlast_dcaapM", R(h, "H_skb_fp_m", **st, **fp, **skb, **m)),
        ("G_routing_only", R(g_ro, "G_ro")),
        ("G_WeightOnly_CtxFS", R(g_wc, "G_wonly")),
        ("H_WC_FastSlow_nonctx", R(h_fs, "H_fs")),
    ]
    for lab, c in p2_defs:
        jobs.append((lab, P2, c, SEEDS15, "P2"))
    # Reproducibility: B2_1 on the original 10 alone, and each of the 15 alone
    jobs.append(("B2_1_orig10_batch", P2, R(h, "B2_1", **st), SEEDS_OLD, "repro"))
    for s in SEEDS15:
        jobs.append((f"B2_1_single_{s}", P2, R(h, "B2_1", **st), [s], "repro"))
    p3h_defs = [
        ("Common_G_dcaapM_ref", R(g_ro, "c_g_m", **m, temporal_feature_mode="two_window_dend")),
        ("Common_B2_1_SelTag_static", R(h, "c_b21_s", **st, temporal_feature_mode="two_window_dend")),
        ("Common_B2_1_SelTag_dcaapM", R(h, "c_b21_m", **st, **m, temporal_feature_mode="two_window_dend")),
        ("Common_FullPlast_SelTag_dcaapM", R(h, "c_fp_m", **st, **fp, **m, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_SelTag_static", R(h, "c_skb_s", **st, **skb, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_SelTag_dcaapM", R(h, "c_skb_m", **st, **skb, **m, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_FullPlast_dcaapM", R(h, "c_skb_fp_m", **st, **fp, **skb, **m, temporal_feature_mode="two_window_dend")),
        ("Common_SharedKB_FullPlast_dcaapM_st30", R(h, "c_skb_fp_m_30", **st, **fp, **skb, **m, routing_freeze_first_n_trials=30, temporal_feature_mode="two_window_dend")),
    ]
    for lab, c in p3h_defs:
        jobs.append((lab, P3H, c, SEEDS_NEW, "P3H"))

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(job, jobs))
    by = {r["label"]: r for r in rows}

    results = {}
    for r in rows:
        per = r.pop("_per")
        if r["group"] == "P2":
            r["all15"] = agg(per, SEEDS15)
            r["old10"] = agg(per, SEEDS_OLD)
            r["fresh5"] = agg(per, SEEDS_NEW)
        elif r["group"] == "P3H":
            r["all5"] = agg(per, SEEDS_NEW)
        results[r["label"]] = r

    # Reproducibility checks
    b15 = by["B2_1_H_selective_tag_q50_p2"]["per_seed"]
    repro = {"single_vs_15batch": {}, "orig10batch_vs_15batch": {}}
    maxdiff = 0.0
    keys = ["A_pre", "A_post", "Fgt", "B60", "Joint", "dAULC", "low_budget_dAULC", "infGap_A", "infGap_B"]
    for s in SEEDS15:
        one = by[f"B2_1_single_{s}"]["per_seed"][str(s)]
        d = {k: abs(one[k] - b15[str(s)][k]) for k in keys}
        maxdiff = max(maxdiff, max(d.values()))
        repro["single_vs_15batch"][str(s)] = {"max_abs_diff": max(d.values()), "single": {k: one[k] for k in keys}, "batch15": {k: b15[str(s)][k] for k in keys}}
    b10 = by["B2_1_orig10_batch"]["per_seed"]
    for s in SEEDS_OLD:
        d = max(abs(b10[str(s)][k] - b15[str(s)][k]) for k in keys)
        maxdiff = max(maxdiff, d)
        repro["orig10batch_vs_15batch"][str(s)] = d
    repro["max_abs_diff_all"] = maxdiff
    repro["identical"] = bool(maxdiff == 0.0)

    env = {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
           "backend": "cpu_float64", "torch_threads_per_worker": 1}
    OUT.write_text(json.dumps({"protocol": "canonical Phase 5C.3 WP-B (pair_focused, temp 0.05, 5C.3 eval order)",
                               "seeds_old": SEEDS_OLD, "seeds_new": SEEDS_NEW, "environment": env,
                               "results": results, "reproducibility": repro, "elapsed_s": round(time.time() - t0, 2)}, indent=2) + "\n", encoding="utf-8")

    print(f"elapsed {time.time()-t0:.1f}s; repro identical={repro['identical']} maxdiff={maxdiff}")
    print("P2 label | J15 Fgt15 (sd, #seeds>0.03) B60 | dAULC15 CI pos | lb15 | fresh5 Fgt / dAULC | old10 Fgt | ctxA/ctxB | gapA,gapB")
    for lab, _ in p2_defs:
        r = results[lab]; a = r["all15"]; f = r["fresh5"]; o = r["old10"]
        print(f"{lab:30s} | {a['Joint']:.4f} {a['Fgt']:+.4f} (sd {a['Fgt_sd']:.4f}, {a['seeds_Fgt_gt_0.030']}) {a['B60']:.4f} | {a['dAULC']:+.4f} {a['dAULC_ci95']} {a['dAULC_pos']} | {a['low_budget_dAULC']:+.4f} {a['low_budget_ci95']} | {f['Fgt']:+.4f} / {f['dAULC']:+.4f} {f['dAULC_pos']} | {o['Fgt']:+.4f} | {a['ctx_id_acc_A_post']:.3f}/{a['ctx_id_acc_B60']:.3f} | {a['infGap_A']:+.4f},{a['infGap_B']:+.4f}")
    print("P3H label | A_post Fgt B60 Joint dAULC pos | ctxB")
    for lab, _ in p3h_defs:
        a = results[lab]["all5"]
        print(f"{lab:40s} | {a['A_post']:.4f} {a['Fgt']:+.4f} {a['B60']:.4f} {a['Joint']:.4f} {a['dAULC']:+.4f} {a['dAULC_ci95']} {a['dAULC_pos']} | {a['ctx_id_acc_B60']:.3f}")
    print("B2_1 per-seed:")
    for s in SEEDS15:
        p = b15[str(s)]
        print(f"  {s}: A_pre {p['A_pre']:.3f} A_post {p['A_post']:.3f} Fgt {p['Fgt']:+.4f} B60 {p['B60']:.3f} J {p['Joint']:.4f} dAULC {p['dAULC']:+.4f} lb {p['low_budget_dAULC']:+.4f} gapA {p['infGap_A']:+.3f} gapB {p['infGap_B']:+.3f}")


if __name__ == "__main__":
    main()

