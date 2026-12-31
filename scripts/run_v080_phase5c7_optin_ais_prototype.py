"""Phase 5C.7: Opt-in minimal_na AIS + NMDA + Human L2/3 Synapse Profiles + Configurable Fan-In.

Runs real online training (not replay decoding) on fresh unused dev seeds 831-835 across:
  - P2_Cap7_PartialConflict_Reuse (canonical 5C.3/5C.4 protocol: pair_focused, infer_temp=0.05,
    5C.3 eval order, weight_fast_clip=1.0 for full-plasticity variants)
  - P3_TemporalSequence_OrderTransfer
  - P3H_Dev_L1

Compares control (default AdEx), minimal_na alone, minimal_na+NMDA, and full combinations
(Hunt 2022-like and Planert FastAP-like profiles with configurable fan-in), across learned,
fixed, and randomized routing.
No parameters are tuned on task results; profile conductances are engineering calibrations to
direct human L2/3 EPSP/NMDA/PPR literature targets only.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [831, 832, 833, 834, 835]
BUDGETS = [6, 12, 30, 60]
LOW_BUDGETS = [6, 12, 30]
CANON = dict(context_signature_mode="pair_focused", context_infer_temp=0.05)
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C7_OPTIN_AIS_RESULTS.json")
TCRIT = {4: 2.7764, 9: 2.2622, 14: 2.1448}


def ci95(vals: List[float]) -> List[float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    t = TCRIT.get(n - 1, 1.96)
    return [round(m - t * se, 4), round(m + t * se, 4)]


def _routing_cosine(r0: np.ndarray, r1: np.ndarray) -> float:
    a = r0.reshape(-1)
    b = r1.reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    return float(np.dot(a, b) / (na * nb))


def _run_condition_worker(args: Tuple[str, str, Dict[str, Any], List[int]]) -> Tuple[str, Dict[str, Any]]:
    cond_name, pair, cfg_dict, seeds = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = Phase5Config(**cfg_dict)
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(pair, sb) for sb in bundles]
    inits = [sb.model_init_seed for sb in bundles]

    net = BatchedPhase5TransferNetwork(cfg, inits)
    n_train_a = len(ds[0]["train_a"])
    spk_a = np.zeros(len(seeds), dtype=np.float64)
    sil_a = np.zeros(len(seeds), dtype=np.float64)
    for i in range(n_train_a):
        outs = net.run_trial_batch([d["train_a"][i] for d in ds], learn=True, record_traces=True)
        for bi, o in enumerate(outs):
            sp = float(np.sum(o["traces"]["spk_out"]))
            spk_a[bi] += sp
            if sp == 0.0:
                sil_a[bi] += 1.0

    a0e = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    a0 = [float(e["acc"]) for e in a0e]

    r_pre = net.routing_logits.copy() if net.routing_logits is not None else None
    net.consolidate_routing()
    net.consolidate_weights()

    btr: Dict[int, List[float]] = {}
    bctx: Dict[int, List[float]] = {}
    spk_b = np.zeros(len(seeds), dtype=np.float64)
    sil_b = np.zeros(len(seeds), dtype=np.float64)
    for step in range(1, 61):
        outs = net.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True, record_traces=True)
        for bi, o in enumerate(outs):
            sp = float(np.sum(o["traces"]["spk_out"]))
            spk_b[bi] += sp
            if sp == 0.0:
                sil_b[bi] += 1.0
        if step in BUDGETS:
            ev = net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)
            btr[step] = [float(e["acc"]) for e in ev]
            bctx[step] = [float(e["context_id_acc"]) for e in ev]

    r_post = net.routing_logits.copy() if net.routing_logits is not None else None
    # Canonical 5C.3 eval order: B60 oracle -> A_post inferred -> A_post oracle
    bora = net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)
    a1e = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    a1o = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)
    a1 = [float(e["acc"]) for e in a1e]

    # Scratch Task B for exact dAULC
    sc = BatchedPhase5TransferNetwork(cfg, inits)
    bsc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            ev = sc.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)
            bsc[step] = [float(e["acc"]) for e in ev]

    per_seed: Dict[str, Any] = {}
    for i, s in enumerate(seeds):
        aulc_tr = float(np.mean([btr[b][i] for b in BUDGETS]))
        aulc_sc = float(np.mean([bsc[b][i] for b in BUDGETS]))
        da = aulc_tr - aulc_sc
        lb = float(np.mean([btr[b][i] for b in LOW_BUDGETS])) - float(np.mean([bsc[b][i] for b in LOW_BUDGETS]))
        cos_r = _routing_cosine(r_pre[i], r_post[i]) if (r_pre is not None and r_post is not None) else 1.0
        tot_trials = n_train_a + 60
        per_seed[str(s)] = {
            "A_pre": a0[i],
            "A_post": a1[i],
            "Fgt": a0[i] - a1[i],
            "B60": btr[60][i],
            "B60_scratch": bsc[60][i],
            "Joint": 0.5 * (a1[i] + btr[60][i]),
            "AULC": aulc_tr,
            "AULC_scratch": aulc_sc,
            "dAULC": da,
            "low_budget_dAULC": lb,
            "infGap_A": float(a1o[i]["acc"]) - a1[i],
            "infGap_B": float(bora[i]["acc"]) - btr[60][i],
            "ctx_id_acc_A_post": float(a1e[i]["context_id_acc"]),
            "ctx_id_acc_B60": bctx[60][i],
            "cosR": cos_r,
            "mean_spks_A": float(spk_a[i] / n_train_a),
            "mean_spks_B": float(spk_b[i] / 60.0),
            "mean_spks_all": float((spk_a[i] + spk_b[i]) / tot_trials),
            "silent_rate_A": float(sil_a[i] / n_train_a),
            "silent_rate_B": float(sil_b[i] / 60.0),
            "silent_rate_all": float((sil_a[i] + sil_b[i]) / tot_trials),
            "curve": {str(b): btr[b][i] for b in BUDGETS},
            "curve_scratch": {str(b): bsc[b][i] for b in BUDGETS},
        }

    def _agg(k: str) -> float:
        return round(float(np.mean([per_seed[str(s)][k] for s in seeds])), 4)

    da_list = [per_seed[str(s)]["dAULC"] for s in seeds]
    lb_list = [per_seed[str(s)]["low_budget_dAULC"] for s in seeds]
    summary = {
        "pair": pair,
        "routing_mode": cfg.routing_mode,
        "ais_mode": cfg.ais_mode,
        "nmda_enabled": cfg.nmda_enabled,
        "synapse_profile": cfg.synapse_profile,
        "fan_in_per_channel": cfg.fan_in_per_channel,
        "A_pre": _agg("A_pre"),
        "A_post": _agg("A_post"),
        "Fgt": _agg("Fgt"),
        "B60": _agg("B60"),
        "B60_scratch": _agg("B60_scratch"),
        "Joint": _agg("Joint"),
        "AULC": _agg("AULC"),
        "AULC_scratch": _agg("AULC_scratch"),
        "dAULC": _agg("dAULC"),
        "dAULC_pos": int(sum(1 for x in da_list if x > 0.0)),
        "dAULC_ci95": ci95(da_list),
        "low_budget_dAULC": _agg("low_budget_dAULC"),
        "low_budget_dAULC_pos": int(sum(1 for x in lb_list if x > 0.0)),
        "low_budget_dAULC_ci95": ci95(lb_list),
        "infGap_A": _agg("infGap_A"),
        "infGap_B": _agg("infGap_B"),
        "cosR": _agg("cosR"),
        "mean_spks_all": _agg("mean_spks_all"),
        "silent_rate_all": _agg("silent_rate_all"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_seed": per_seed,
    }
    return cond_name, summary


def build_experiment_matrix() -> List[Tuple[str, str, Phase5Config]]:
    base5c2 = build_phase5c2_configs(precision="cpu_float64")
    # Canonical P2 base: H_WC_CtxFastSlow + selective-tag q50_p2 + dcaap_m + full-plasticity (clip=1.0)
    p2_base = dataclasses.replace(
        base5c2["H_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        weight_tag_sharpen_power=2.0,
        weight_tag_quantile_floor=0.5,
        weight_ctx_full_plasticity=True,
        weight_fast_clip=1.0,
    )
    # Canonical P3 / P3H base: G_WC_CtxFastSlow + dcaap_m + two_window_dend
    p3_base = dataclasses.replace(
        base5c2["G_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        temporal_feature_mode="two_window_dend",
    )

    variants = [
        ("control", dict(ais_mode="adex", nmda_enabled=False, synapse_profile="default", fan_in_per_channel=1)),
        ("minimal_na_only", dict(ais_mode="minimal_na", nmda_enabled=False, synapse_profile="default", fan_in_per_channel=1)),
        ("minimal_na_nmda", dict(ais_mode="minimal_na", nmda_enabled=True, synapse_profile="default", fan_in_per_channel=1)),
        ("full_hunt_fi8", dict(ais_mode="minimal_na", nmda_enabled=True, synapse_profile="human_l23_hunt_slowap_like", fan_in_per_channel=8)),
        ("full_planert_fi8", dict(ais_mode="minimal_na", nmda_enabled=True, synapse_profile="human_l23_planert_fastap_like", fan_in_per_channel=8)),
    ]

    jobs: List[Tuple[str, str, Phase5Config]] = []
    for tag, pair, base in [
        ("P2", "P2_Cap7_PartialConflict_Reuse", p2_base),
        ("P3", "P3_TemporalSequence_OrderTransfer", p3_base),
        ("P3H", "P3H_Dev_L1", p3_base),
    ]:
        # Learned routing: all 5 variants
        for vname, kw in variants:
            cname = f"{tag}_{vname}_learned"
            jobs.append((cname, pair, dataclasses.replace(base, name=cname, routing_mode="learned", **kw)))
        # Fixed and randomized routing ablations: control vs full_hunt_fi8
        for rtag, rmode in [("fixed", "fixed_one_per_dendrite"), ("random", "randomized")]:
            for vname in ("control", "full_hunt_fi8"):
                kw = dict(variants)[vname]
                cname = f"{tag}_{vname}_{rtag}"
                jobs.append((cname, pair, dataclasses.replace(base, name=cname, routing_mode=rmode, **kw)))
    return jobs


def main() -> None:
    t_start = time.perf_counter()
    jobs = build_experiment_matrix()
    print(f"Phase 5C.7 training matrix: {len(jobs)} conditions x {len(SEEDS)} fresh dev seeds {SEEDS}", flush=True)
    worker_args = [(cname, pair, dataclasses.asdict(cfg), SEEDS) for cname, pair, cfg in jobs]
    results: Dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_condition_worker, a): a[0] for a in worker_args}
        for fut in concurrent.futures.as_completed(futs):
            cname, res = fut.result()
            results[cname] = res
            print(
                f"  DONE {cname:32s} | J={res['Joint']:.3f} B60={res['B60']:.3f} Fgt={res['Fgt']:+.3f} "
                f"dAULC={res['dAULC']:+.4f}({res['dAULC_pos']}/5) lb={res['low_budget_dAULC']:+.4f} "
                f"spks={res['mean_spks_all']:.2f} sil={res['silent_rate_all']*100:.1f}% ({res['elapsed_s']}s)",
                flush=True,
            )

    # Preserve canonical job order
    ordered = {cname: results[cname] for cname, _, _ in jobs}
    payload = {
        "phase": "5C.7",
        "seeds": SEEDS,
        "budgets": BUDGETS,
        "low_budgets": LOW_BUDGETS,
        "protocol": {
            "precision_mode": "cpu_float64",
            "context_signature_mode": "pair_focused",
            "context_infer_temp": 0.05,
            "eval_order": "5C.3_canonical (A_pre_inf -> consolidate -> B_budgets -> B60_oracle -> A_post_inf -> A_post_oracle)",
            "full_plasticity_weight_fast_clip": 1.0,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "conditions": ordered,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {OUT_PATH} in {payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
