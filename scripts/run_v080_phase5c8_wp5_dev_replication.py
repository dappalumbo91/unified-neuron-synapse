"""Phase 5C.8 WP5: 10-seed fresh development replication and gate review.

Evaluates the 4 key mechanism combinations identified from WP1-WP3 on 10 fresh,
inventory-checked development seeds [2851..2860] (confirmation seeds
remain strictly locked) across P2 (Gates 1, 2, 5) and P3-H (Gates 3, 5).
"""
from __future__ import annotations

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
from scripts.run_v080_phase5c8_wp1_factorial import BUDGETS, CANON, LOW_BUDGETS, run_condition
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [2851, 2852, 2853, 2854, 2855, 2856, 2857, 2858, 2859, 2860]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C8_WP5_DEV_REPLICATION.json")
TCRIT9 = 2.2622


def ci95_10(vals: List[float]) -> List[float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    return [round(m - TCRIT9 * se, 4), round(m + TCRIT9 * se, 4)]


def recompute_ci10(res: Dict[str, Any], seeds: List[int]) -> Dict[str, Any]:
    ps = res["per_seed"]
    res["Joint_ci95_df9"] = ci95_10([ps[str(s)]["Joint"] for s in seeds])
    res["B60_ci95_df9"] = ci95_10([ps[str(s)]["B60"] for s in seeds])
    res["Fgt_ci95_df9"] = ci95_10([ps[str(s)]["Fgt"] for s in seeds])
    res["dAULC_ci95_df9"] = ci95_10([ps[str(s)]["dAULC"] for s in seeds])
    return res


def eval_gate5_oracle_vs_inferred(pair: str, cfg: Phase5Config, seeds: List[int]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(pair, sb) for sb in bundles]
    inits = [sb.model_init_seed for sb in bundles]
    net = BatchedPhase5TransferNetwork(cfg, inits)
    for i in range(len(ds[0]["train_a"])):
        net.run_trial_batch([d["train_a"][i] for d in ds], learn=True)
    net.consolidate_routing()
    net.consolidate_weights()
    for i in range(len(ds[0]["train_b"])):
        net.run_trial_batch([d["train_b"][i] for d in ds], learn=True)
    inf_a = [float(e["acc"]) for e in net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)]
    ora_a = [float(e["acc"]) for e in net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)]
    inf_b = [float(e["acc"]) for e in net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)]
    ora_b = [float(e["acc"]) for e in net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)]
    inf_j = [0.5 * (a + b) for a, b in zip(inf_a, inf_b)]
    ora_j = [0.5 * (a + b) for a, b in zip(ora_a, ora_b)]
    gap = float(np.mean(ora_j) - np.mean(inf_j))
    return {
        "inferred_joint": round(float(np.mean(inf_j)), 4),
        "oracle_joint": round(float(np.mean(ora_j)), 4),
        "oracle_minus_inferred_joint": round(gap, 4),
        "gate5_pass": abs(gap) <= 0.05,
    }


def build_jobs() -> List[Tuple[str, str, Phase5Config]]:
    base5c2 = build_phase5c2_configs(precision="cpu_float64")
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
        routing_mode="learned",
        synapse_profile="default",
        fan_in_per_channel=1,
    )
    p3_base = dataclasses.replace(
        base5c2["G_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        temporal_feature_mode="two_window_dend",
        routing_mode="learned",
        synapse_profile="default",
        fan_in_per_channel=1,
    )
    variants = [
        ("adex_nmdaOff_learned", dict(ais_mode="adex", nmda_enabled=False)),
        ("minimal_na_nmdaOff_learned", dict(ais_mode="minimal_na", nmda_enabled=False)),
        ("minimal_na_nmdaOff_ampaMatched_learned", dict(ais_mode="minimal_na", nmda_enabled=False, synapse_overrides={"g_bar_ampa_nS": 55.0})),
        ("minimal_na_nmdaOn_learned", dict(ais_mode="minimal_na", nmda_enabled=True)),
    ]
    jobs: List[Tuple[str, str, Phase5Config]] = []
    for tag, pair, base in [
        ("P2", "P2_Cap7_PartialConflict_Reuse", p2_base),
        ("P3H", "P3H_Dev_L1", p3_base),
    ]:
        for vname, kw in variants:
            cname = f"{tag}_{vname}"
            jobs.append((cname, pair, dataclasses.replace(base, name=cname, **kw)))
    return jobs


def evaluate_gates(results: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    variants = [
        "adex_nmdaOff_learned",
        "minimal_na_nmdaOff_learned",
        "minimal_na_nmdaOff_ampaMatched_learned",
        "minimal_na_nmdaOn_learned",
    ]
    for v in variants:
        p2 = results.get(f"P2_{v}")
        p3h = results.get(f"P3H_{v}")
        entry: Dict[str, Any] = {}
        if p2:
            g1 = (p2["Joint"] >= 0.930) and (p2["Fgt"] <= 0.030) and (p2["B60"] >= 0.700)
            g2 = (p2["dAULC"] >= 0.020) and (p2["dAULC_pos"] >= 7) and (p2["dAULC_ci95_df9"][0] > 0.0)
            entry["P2"] = {
                "Joint": p2["Joint"], "Joint_ci95": p2["Joint_ci95_df9"],
                "Fgt": p2["Fgt"], "Fgt_ci95": p2["Fgt_ci95_df9"],
                "B60": p2["B60"],
                "dAULC": p2["dAULC"], "dAULC_pos": p2["dAULC_pos"], "dAULC_ci95": p2["dAULC_ci95_df9"],
                "silent_rate_all": p2["silent_rate_all"],
                "G1_pass": g1, "G2_pass": g2,
            }
        if p3h:
            g3 = (p3h["dAULC"] >= 0.030) and (p3h["dAULC_pos"] >= 7) and (p3h["B60"] >= 0.920)
            entry["P3H"] = {
                "Joint": p3h["Joint"], "Joint_ci95": p3h["Joint_ci95_df9"],
                "Fgt": p3h["Fgt"], "Fgt_ci95": p3h["Fgt_ci95_df9"],
                "B60": p3h["B60"], "B60_ci95": p3h["B60_ci95_df9"],
                "dAULC": p3h["dAULC"], "dAULC_pos": p3h["dAULC_pos"], "dAULC_ci95": p3h["dAULC_ci95_df9"],
                "silent_rate_all": p3h["silent_rate_all"],
                "G3_pass": g3,
            }
        summary[v] = entry
    return summary


def main() -> None:
    t0 = time.perf_counter()
    jobs = build_jobs()
    results: Dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            if prev.get("seeds") == SEEDS:
                results = prev.get("conditions", {})
                print(f"Resuming WP5 with {len(results)}/{len(jobs)} completed", flush=True)
        except Exception:
            results = {}

    print(f"Phase 5C.8 WP5: {len(jobs)} conditions x 10 fresh dev seeds {SEEDS} (sequential, 1 thread)", flush=True)
    for idx, (cname, pair, cfg) in enumerate(jobs, 1):
        if cname in results:
            continue
        res = recompute_ci10(run_condition(cname, pair, cfg, SEEDS), SEEDS)
        res["gate5_check"] = eval_gate5_oracle_vs_inferred(pair, cfg, SEEDS)
        results[cname] = res
        print(
            f"  [{idx:02d}/{len(jobs)}] {cname:44s} | J={res['Joint']:.3f} B60={res['B60']:.3f} "
            f"Fgt={res['Fgt']:+.3f} dA={res['dAULC']:+.4f}({res['dAULC_pos']}/10) "
            f"sil={res['silent_rate_all']*100:.1f}% G5_gap={res['gate5_check']['oracle_minus_inferred_joint']:+.4f} ({res['elapsed_s']}s)",
            flush=True,
        )
        payload = {
            "phase": "5C.8",
            "work_package": "WP5_development_replication_and_gate_review",
            "seeds": SEEDS,
            "seed_inventory_check": "Verified 2026-12-30 via git grep and Select-String across scripts/, tests/, docs/validation/, manifests/: zero prior seed uses of 2851-2860; confirmation seeds remain strictly locked.",
            "protocol": "Canonical pair_focused, context_infer_temp=0.05, 5C.3 evaluation order, weight_fast_clip=1.0 on P2, cpu_float64, torch.set_num_threads(1).",
            "budgets": BUDGETS,
            "low_budgets": LOW_BUDGETS,
            "environment": {"python": platform.python_version(), "torch": torch.__version__},
            "completed_count": len(results),
            "total_count": len(jobs),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "conditions": {c: results[c] for c, _, _ in jobs if c in results},
            "gate_summary": evaluate_gates(results),
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"WP5 COMPLETE in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
