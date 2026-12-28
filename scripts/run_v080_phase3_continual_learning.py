"""v0.8.0 Phase 3 — Continual Learning & Consolidation Controlled Ablation Suite.

Evaluates the v0.7.2 Cap 7 continual-learning regimes (partial_conflict first, then full_reversal)
across frozen seeds 101..110 in verified cpu_float64:
  - Step A & B: Integrated_Core_A5 baseline + 4 mechanisms tested INDEPENDENTLY
      (M1_FastSlow, M2_Importance, M3_ContextGated, M4_BudgetedReplay)
      plus M3_ContextGated_NoContextEval (transparency check when context_id is withheld at test).
  - Step C: Principled combinations selected from Step A & B findings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse import (
    ConsolidationHookConfig,
    IntegratedLearningNetwork,
    IntegratedNetworkConfig,
)
from run_v070_caps_3_5_6_7 import SEEDS_10, _gen_stab_trials, summarize

# Frozen v0.7.2 published Cap 7 baselines (never modified)
V072_CAP7_BASELINES: Dict[str, Dict[str, Dict[str, float]]] = {
    "partial_conflict": {
        "UAN_Fixed": {"acc_t1_before": 0.4825, "acc_t2": 0.5225, "acc_t1_after": 0.4825, "joint_score": 0.5025, "forgetting": 0.0000},
        "UAN_ThreeFactor_STDP_A5": {"acc_t1_before": 0.8350, "acc_t2": 0.6200, "acc_t1_after": 0.5850, "joint_score": 0.6025, "forgetting": 0.2500},
        "ParamMatched_Linear_8p": {"acc_t1_before": 0.9225, "acc_t2": 0.9425, "acc_t1_after": 0.8375, "joint_score": 0.8900, "forgetting": 0.0850},
        "Conv_MLP_130p": {"acc_t1_before": 0.9175, "acc_t2": 0.9600, "acc_t1_after": 0.7850, "joint_score": 0.8725, "forgetting": 0.1325},
        "Conv_GRU_230p": {"acc_t1_before": 0.5000, "acc_t2": 0.5350, "acc_t1_after": 0.5400, "joint_score": 0.5375, "forgetting": -0.0400},
    },
    "full_reversal": {
        "UAN_Fixed": {"acc_t1_before": 0.4825, "acc_t2": 0.5150, "acc_t1_after": 0.4825, "joint_score": 0.49875, "forgetting": 0.0000},
        "UAN_ThreeFactor_STDP_A5": {"acc_t1_before": 0.8350, "acc_t2": 0.7625, "acc_t1_after": 0.2450, "joint_score": 0.50375, "forgetting": 0.5900},
        "ParamMatched_Linear_8p": {"acc_t1_before": 0.9225, "acc_t2": 0.9450, "acc_t1_after": 0.0550, "joint_score": 0.5000, "forgetting": 0.8675},
        "Conv_MLP_130p": {"acc_t1_before": 0.9175, "acc_t2": 0.9625, "acc_t1_after": 0.0625, "joint_score": 0.5125, "forgetting": 0.8550},
        "Conv_GRU_230p": {"acc_t1_before": 0.5000, "acc_t2": 0.5000, "acc_t1_after": 0.5000, "joint_score": 0.5000, "forgetting": 0.0000},
    },
}

LINEAR_JOINT_BENCHMARK: Dict[str, float] = {
    "partial_conflict": 0.8900,
    "full_reversal": 0.5000,
}


def build_condition_config(cond: str, seed: int) -> Tuple[IntegratedNetworkConfig, bool]:
    """Return (IntegratedNetworkConfig, eval_uses_context) for a Phase 3 condition."""
    if cond == "Integrated_Core_A5":
        return IntegratedNetworkConfig.for_cap7(seed=seed, num_columns=1, precision_policy="cpu_float64"), False

    if cond == "M1_FastSlow":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=1,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    fast_slow_weights=True,
                    fast_slow_consolidate_rate=0.50,
                    fast_slow_boundary_decay=0.0,
                    fast_slow_lr_scale=1.0,
                    fast_slow_w_fast_max=1.50,
                    consolidation_interval_trials=0,
                ),
                precision_policy="cpu_float64",
            ),
            False,
        )

    if cond == "M2_Importance":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=1,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    importance_protection=True,
                    importance_protection_strength=0.70,
                    importance_damping=0.50,
                ),
                precision_policy="cpu_float64",
            ),
            False,
        )

    if cond == "M3_ContextGated":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=2,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    context_gated_subpopulations=True,
                    inactive_plasticity_gain=0.0,
                ),
                precision_policy="cpu_float64",
            ),
            True,
        )

    if cond == "M3_ContextGated_NoContextEval":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=2,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    context_gated_subpopulations=True,
                    inactive_plasticity_gain=0.0,
                ),
                precision_policy="cpu_float64",
            ),
            False,
        )

    if cond == "M4_BudgetedReplay":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=1,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    budgeted_replay=True,
                    replay_buffer_capacity=16,
                    replay_every_n_trials=2,
                    replay_batch_size=1,
                ),
                precision_policy="cpu_float64",
            ),
            False,
        )

    # Step C principled combinations (added cleanly here for full reproducibility)
    if cond == "C1_FastSlow_Replay":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=1,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    fast_slow_weights=True,
                    budgeted_replay=True,
                    fast_slow_consolidate_rate=0.50,
                    fast_slow_boundary_decay=0.0,
                    fast_slow_lr_scale=1.0,
                    fast_slow_w_fast_max=1.50,
                    replay_buffer_capacity=16,
                    replay_every_n_trials=2,
                    replay_batch_size=1,
                ),
                precision_policy="cpu_float64",
            ),
            False,
        )

    if cond == "C2_Importance_Replay":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=1,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    importance_protection=True,
                    budgeted_replay=True,
                    importance_protection_strength=0.70,
                    importance_damping=0.50,
                    replay_buffer_capacity=16,
                    replay_every_n_trials=2,
                    replay_batch_size=1,
                ),
                precision_policy="cpu_float64",
            ),
            False,
        )

    if cond == "C3_ContextGated_FastSlow_Importance":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=2,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    context_gated_subpopulations=True,
                    fast_slow_weights=True,
                    importance_protection=True,
                    inactive_plasticity_gain=0.0,
                    fast_slow_consolidate_rate=0.50,
                    fast_slow_boundary_decay=0.0,
                    importance_protection_strength=0.70,
                    importance_damping=0.50,
                ),
                precision_policy="cpu_float64",
            ),
            True,
        )

    if cond == "C4_ContextGated_OP4ab":
        return (
            IntegratedNetworkConfig.for_cap7(
                seed=seed,
                num_columns=2,
                op4a_enabled=True,
                op4b_enabled=True,
                consolidation=ConsolidationHookConfig(
                    enabled=True,
                    context_gated_subpopulations=True,
                    inactive_plasticity_gain=0.0,
                ),
                precision_policy="cpu_float64",
            ),
            True,
        )

    raise ValueError(f"Unknown Phase 3 condition: {cond!r}")


def _eval_one(args: Tuple[str, str, int]) -> Tuple[str, str, int, Dict[str, Any]]:
    regime, cond, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    t1_tr = _gen_stab_trials(np.random.default_rng(seed + 7100), 60, "t1")
    t1_te = _gen_stab_trials(np.random.default_rng(seed + 7200), 40, "t1")
    if regime == "partial_conflict":
        t2_tr = _gen_stab_trials(np.random.default_rng(seed + 7300), 60, "partial_t2")
        t2_te = _gen_stab_trials(np.random.default_rng(seed + 7400), 40, "partial_t2")
    elif regime == "full_reversal":
        t2_tr = _gen_stab_trials(np.random.default_rng(seed + 7500), 60, "full_t2")
        t2_te = _gen_stab_trials(np.random.default_rng(seed + 7600), 40, "full_t2")
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    cfg, eval_uses_ctx = build_condition_config(cond, seed)
    net = IntegratedLearningNetwork(cfg, device="cpu")
    acc_info = net.accounting().to_dict()

    # Phase A: Train Task 1
    for sp, y in t1_tr:
        net.run_trial(sp, target_y=y, learn=True, context_id="task_1")

    t1_eval_ctx: Optional[str] = "task_1" if eval_uses_ctx else None
    t2_eval_ctx: Optional[str] = "task_2" if eval_uses_ctx else None

    acc_t1_b = sum(1 for sp, y in t1_te if net.run_trial(sp, learn=False, context_id=t1_eval_ctx).pred == y) / len(t1_te)

    # Task boundary consolidation
    net.notify_task_boundary("task_1")

    # Phase B: Train Task 2
    for sp, y in t2_tr:
        net.run_trial(sp, target_y=y, learn=True, context_id="task_2")

    acc_t2 = sum(1 for sp, y in t2_te if net.run_trial(sp, learn=False, context_id=t2_eval_ctx).pred == y) / len(t2_te)
    acc_t1_a = sum(1 for sp, y in t1_te if net.run_trial(sp, learn=False, context_id=t1_eval_ctx).pred == y) / len(t1_te)

    forgetting = float(acc_t1_b - acc_t1_a)
    joint_score = float(0.5 * (acc_t1_a + acc_t2))
    budget = net.consolidation_hook.budget_summary()
    lin_j = LINEAR_JOINT_BENCHMARK[regime]

    return regime, cond, seed, {
        "T1_before": float(acc_t1_b),
        "T2_acquisition": float(acc_t2),
        "T1_after": float(acc_t1_a),
        "joint_score": joint_score,
        "forgetting": forgetting,
        "T2_passed_070": bool(acc_t2 >= 0.70),
        "beats_linear_joint": bool(joint_score > lin_j),
        "trainable_params": int(acc_info["trainable_parameters"]),
        "total_params": int(acc_info["total_parameters"]),
        "directed_edges": int(acc_info["directed_edges"]),
        "extra_state_params": int(budget.get("extra_state_params", 0)),
        "extra_replay_trials": int(budget.get("extra_replay_trials", 0)),
        "uses_context_signal_train": bool(budget.get("uses_context_signal", False)),
        "uses_context_signal_eval": bool(eval_uses_ctx),
        "budget_summary": budget,
        "wall_s": time.perf_counter() - t0,
    }


def summarize_condition(regime: str, cond: str, per_seed: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    t1b = [per_seed[s]["T1_before"] for s in seeds]
    t2 = [per_seed[s]["T2_acquisition"] for s in seeds]
    t1a = [per_seed[s]["T1_after"] for s in seeds]
    js = [per_seed[s]["joint_score"] for s in seeds]
    fg = [per_seed[s]["forgetting"] for s in seeds]

    t2_mean = float(np.mean(t2))
    j_mean = float(np.mean(js))
    lin_j = LINEAR_JOINT_BENCHMARK[regime]
    t2_pass = bool(t2_mean >= 0.70)
    beats_lin = bool(j_mean > lin_j)
    sample = per_seed[seeds[0]]

    return {
        "T1_before": summarize(t1b),
        "T2_acquisition": summarize(t2),
        "T1_after": summarize(t1a),
        "joint_score": summarize(js),
        "forgetting": summarize(fg),
        "seeds_T2_ge_070": int(sum(1 for x in t2 if x >= 0.70)),
        "T2_passed_070": t2_pass,
        "beats_linear_joint": beats_lin,
        "passed_regime_gate": bool(t2_pass and beats_lin),
        "linear_joint_target": lin_j,
        "trainable_params": sample["trainable_params"],
        "total_params": sample["total_params"],
        "directed_edges": sample["directed_edges"],
        "extra_state_params": sample["extra_state_params"],
        "extra_replay_trials": sample["extra_replay_trials"],
        "uses_context_signal_train": sample["uses_context_signal_train"],
        "uses_context_signal_eval": sample["uses_context_signal_eval"],
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.8.0 Phase 3 Continual Learning Ablations")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--stage",
        choices=("individual", "combined", "all"),
        default="individual",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE3_CONTINUAL_LEARNING.json"),
    )
    args = parser.parse_args()

    ind_conds = [
        "Integrated_Core_A5",
        "M1_FastSlow",
        "M2_Importance",
        "M3_ContextGated",
        "M3_ContextGated_NoContextEval",
        "M4_BudgetedReplay",
    ]
    comb_conds = [
        "C1_FastSlow_Replay",
        "C2_Importance_Replay",
        "C3_ContextGated_FastSlow_Importance",
        "C4_ContextGated_OP4ab",
    ]
    if args.stage == "individual":
        conds = ind_conds
    elif args.stage == "combined":
        conds = comb_conds
    else:
        conds = ind_conds + comb_conds

    out_path = Path(args.out)
    existing: Dict[str, Any] = {}
    if out_path.exists() and args.stage == "combined":
        existing = json.loads(out_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    regimes_out: Dict[str, Dict[str, Any]] = existing.get("regimes", {"partial_conflict": {}, "full_reversal": {}})

    # Strictly run partial_conflict first (Step A), then full_reversal (Step B)
    for regime in ("partial_conflict", "full_reversal"):
        print(f"=== Running regime: {regime} ({len(conds)} conditions x 10 seeds, workers={args.workers}) ===", flush=True)
        tasks = [(regime, cond, seed) for cond in conds for seed in SEEDS_10]
        raw: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in conds}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for reg, cond, seed, rec in ex.map(_eval_one, tasks):
                raw[cond][str(seed)] = rec
        for cond in conds:
            summary = summarize_condition(regime, cond, raw[cond])
            regimes_out[regime][cond] = summary
            print(
                f"  [{regime:16s}] {cond:36s} "
                f"T1b={summary['T1_before']['mean']:.4f} "
                f"T2={summary['T2_acquisition']['mean']:.4f} ({summary['seeds_T2_ge_070']:2d}/10) "
                f"T1a={summary['T1_after']['mean']:.4f} "
                f"J={summary['joint_score']['mean']:.4f} "
                f"F={summary['forgetting']['mean']:.4f} "
                f"PASS={summary['passed_regime_gate']}",
                flush=True,
            )

    payload = {
        "phase": "v0.8.0_phase3_continual_learning",
        "device": "cpu_float64",
        "seeds": list(SEEDS_10),
        "workers": args.workers,
        "total_wall_s": time.perf_counter() - t_start,
        "v072_baselines": V072_CAP7_BASELINES,
        "linear_joint_benchmark": LINEAR_JOINT_BENCHMARK,
        "regimes": regimes_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Phase 3 results to {out_path} in {payload['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

