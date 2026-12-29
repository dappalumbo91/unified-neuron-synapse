"""v0.8.0 Phase 3B — Partial-Conflict Routing & Branch-Aware Readout Fix.

Implements the frozen protocol in docs/validation/V0_8_0_PHASE3B_ROUTING_PROTOCOL.md:
  - Stage 1 (--stage dev): Evaluate candidates R0..R5 on fresh development seeds 201..205
    across partial_conflict and full_reversal, then select one minimal winner using the
    frozen selection rule (no confirmation leakage).
  - Stage 2 (--stage confirm): Evaluate R0_Baseline_Modulo, the selected winner, and
    ParamMatched_Linear_8p on 10 unseen fresh confirmation seeds 301..310, plus evaluate
    the selected winner on historical seeds 101..110 for direct v0.7.2/Phase 3 parity,
    and run a Cap 3-5 single-seed non-regression check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from run_v070_caps_3_5_6_7 import (
    SEEDS_10,
    _gen_delayed_assoc_trials,
    _gen_seq_trials,
    _gen_stab_trials,
    _run_online_torch_stability,
    summarize,
)

DEV_SEEDS: Tuple[int, ...] = (201, 202, 203, 204, 205)
CONFIRM_SEEDS: Tuple[int, ...] = (301, 302, 303, 304, 305, 306, 307, 308, 309, 310)
HIST_SEEDS: Tuple[int, ...] = tuple(SEEDS_10)

CANDIDATES: Tuple[str, ...] = (
    "R0_Baseline_Modulo",
    "R1_BranchAware_Readout",
    "R2_K4_OnePerDendrite_Raw",
    "R3_K4_OnePerDendrite_AreaConserved",
    "R4_K4_AreaConserved_BranchReadout",
    "R5_K2_DualDendrite_Fanout",
)

HISTORICAL_LINEAR_JOINT: Dict[str, float] = {
    "partial_conflict": 0.8900,
    "full_reversal": 0.5000,
}


def build_candidate_config(cond: str, seed: int) -> IntegratedNetworkConfig:
    cons = ConsolidationHookConfig(
        enabled=True,
        context_gated_subpopulations=True,
        inactive_plasticity_gain=0.0,
    )
    if cond == "R0_Baseline_Modulo":
        return IntegratedNetworkConfig.for_cap7(
            seed=seed, num_columns=2, num_dendrites=2,
            dendrite_routing="modulo", readout_mode="spike_count",
            consolidation=cons, precision_policy="cpu_float64",
        )
    if cond == "R1_BranchAware_Readout":
        return IntegratedNetworkConfig.for_cap7(
            seed=seed, num_columns=2, num_dendrites=2,
            dendrite_routing="modulo", readout_mode="branch_aware_spike_count",
            branch_weight=0.5, consolidation=cons, precision_policy="cpu_float64",
        )
    if cond == "R2_K4_OnePerDendrite_Raw":
        return IntegratedNetworkConfig.for_cap7(
            seed=seed, num_columns=2, num_dendrites=4,
            dendrite_routing="one_per_dendrite", readout_mode="spike_count",
            conserve_dendritic_area=False, consolidation=cons, precision_policy="cpu_float64",
        )
    if cond == "R3_K4_OnePerDendrite_AreaConserved":
        return IntegratedNetworkConfig.for_cap7(
            seed=seed, num_columns=2, num_dendrites=4,
            dendrite_routing="one_per_dendrite", readout_mode="spike_count",
            conserve_dendritic_area=True, consolidation=cons, precision_policy="cpu_float64",
        )
    if cond == "R4_K4_AreaConserved_BranchReadout":
        return IntegratedNetworkConfig.for_cap7(
            seed=seed, num_columns=2, num_dendrites=4,
            dendrite_routing="one_per_dendrite", readout_mode="branch_aware_spike_count",
            branch_weight=0.5, conserve_dendritic_area=True,
            consolidation=cons, precision_policy="cpu_float64",
        )
    if cond == "R5_K2_DualDendrite_Fanout":
        return IntegratedNetworkConfig.for_cap7(
            seed=seed, num_columns=2, num_dendrites=2,
            dendrite_routing="all_dendrites", readout_mode="spike_count",
            consolidation=cons, precision_policy="cpu_float64",
        )
    raise ValueError(f"Unknown Phase 3B candidate: {cond!r}")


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

    if cond == "ParamMatched_Linear_8p":
        lin = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "linear")
        return regime, cond, seed, {
            "T1_before": float(lin["acc_t1_before"]),
            "T2_acquisition": float(lin["acc_t2"]),
            "T1_after": float(lin["acc_t1_after"]),
            "joint_score": float(lin["joint_score"]),
            "forgetting": float(lin["forgetting"]),
            "T2_passed_070": bool(lin["acc_t2"] >= 0.70),
            "trainable_params": int(lin["trainable_params"]),
            "total_params": int(lin["total_params"]),
            "directed_edges": int(lin["directed_edges"]),
            "total_compartments": 0,
            "readout_parameters": 0,
            "extra_state_params": 0,
            "wall_s": float(lin["wall_s"]),
        }

    cfg = build_candidate_config(cond, seed)
    net = IntegratedLearningNetwork(cfg, device="cpu")
    acc_info = net.accounting().to_dict()

    for sp, y in t1_tr:
        net.run_trial(sp, target_y=y, learn=True, context_id="task_1")
    acc_t1_b = sum(1 for sp, y in t1_te if net.run_trial(sp, learn=False, context_id="task_1").pred == y) / len(t1_te)
    net.notify_task_boundary("task_1")
    for sp, y in t2_tr:
        net.run_trial(sp, target_y=y, learn=True, context_id="task_2")
    acc_t2 = sum(1 for sp, y in t2_te if net.run_trial(sp, learn=False, context_id="task_2").pred == y) / len(t2_te)
    acc_t1_a = sum(1 for sp, y in t1_te if net.run_trial(sp, learn=False, context_id="task_1").pred == y) / len(t1_te)

    forgetting = float(acc_t1_b - acc_t1_a)
    joint_score = float(0.5 * (acc_t1_a + acc_t2))
    budget = net.consolidation_hook.budget_summary()

    return regime, cond, seed, {
        "T1_before": float(acc_t1_b),
        "T2_acquisition": float(acc_t2),
        "T1_after": float(acc_t1_a),
        "joint_score": joint_score,
        "forgetting": forgetting,
        "T2_passed_070": bool(acc_t2 >= 0.70),
        "trainable_params": int(acc_info["trainable_parameters"]),
        "total_params": int(acc_info["total_parameters"]),
        "directed_edges": int(acc_info["directed_edges"]),
        "total_compartments": int(acc_info["total_compartments"]),
        "readout_parameters": int(acc_info["readout_parameters"]),
        "extra_state_params": int(budget.get("extra_state_params", 0)),
        "dendrite_routing": cfg.routing[0].dendrite_routing,
        "readout_mode": cfg.readouts[0].mode,
        "num_dendrites": cfg.layers[0].unit.num_dendrites,
        "wall_s": time.perf_counter() - t0,
    }


def summarize_condition(
    regime: str,
    per_seed: Dict[str, Dict[str, Any]],
    linear_joint_target: Optional[float] = None,
) -> Dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    t1b = [per_seed[s]["T1_before"] for s in seeds]
    t2 = [per_seed[s]["T2_acquisition"] for s in seeds]
    t1a = [per_seed[s]["T1_after"] for s in seeds]
    js = [per_seed[s]["joint_score"] for s in seeds]
    fg = [per_seed[s]["forgetting"] for s in seeds]

    t2_mean = float(np.mean(t2))
    j_mean = float(np.mean(js))
    sample = per_seed[seeds[0]]
    lin_t = HISTORICAL_LINEAR_JOINT[regime] if linear_joint_target is None else float(linear_joint_target)
    t2_pass = bool(t2_mean >= 0.70)
    beats_lin = bool(j_mean > lin_t)

    return {
        "T1_before": summarize(t1b),
        "T2_acquisition": summarize(t2),
        "T1_after": summarize(t1a),
        "joint_score": summarize(js),
        "forgetting": summarize(fg),
        "seeds_T2_ge_070": int(sum(1 for x in t2 if x >= 0.70)),
        "n_seeds": len(seeds),
        "T2_passed_070": t2_pass,
        "beats_linear_joint": beats_lin,
        "passed_regime_gate": bool(t2_pass and beats_lin),
        "linear_joint_target": lin_t,
        "trainable_params": sample["trainable_params"],
        "total_params": sample["total_params"],
        "directed_edges": sample["directed_edges"],
        "total_compartments": sample["total_compartments"],
        "readout_parameters": sample["readout_parameters"],
        "extra_state_params": sample["extra_state_params"],
        "per_seed": per_seed,
    }


def select_winner(dev_regimes: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """Apply the frozen Phase 3B selection rule strictly on dev seeds."""
    rows = []
    for cond in CANDIDATES:
        pc = dev_regimes["partial_conflict"][cond]
        fr = dev_regimes["full_reversal"][cond]
        qualifies = (
            pc["T2_acquisition"]["mean"] >= 0.70
            and fr["T2_acquisition"]["mean"] >= 0.70
            and pc["forgetting"]["mean"] <= 0.05
            and fr["forgetting"]["mean"] <= 0.05
        )
        min_j = min(pc["joint_score"]["mean"], fr["joint_score"]["mean"])
        rows.append({
            "cond": cond,
            "qualifies": qualifies,
            "min_joint": min_j,
            "partial_joint": pc["joint_score"]["mean"],
            "full_joint": fr["joint_score"]["mean"],
            "partial_t2": pc["T2_acquisition"]["mean"],
            "full_t2": fr["T2_acquisition"]["mean"],
            "total_params": pc["total_params"],
            "directed_edges": pc["directed_edges"],
            "total_compartments": pc["total_compartments"],
        })
    pool = [r for r in rows if r["qualifies"]] or rows
    best_min_j = max(r["min_joint"] for r in pool)
    near_best = [r for r in pool if (best_min_j - r["min_joint"]) <= 0.005]
    near_best.sort(key=lambda r: (r["total_params"], r["directed_edges"], r["total_compartments"], -r["min_joint"]))
    winner = near_best[0]["cond"]
    return winner, {"candidates": rows, "selected": winner, "best_min_joint": best_min_j}


def _winner_mechanism_probe(winner: str, seed: int = 101) -> Dict[str, Any]:
    """Single-seed Cap 3 / Cap 5 probe with the winner's routing/readout applied to the Cap 3/5 configs.

    Informational only: uses the frozen Phase 2 Cap 3 / Cap 5 generators and RNG streams.
    """
    torch.set_num_threads(1)
    w_cfg = build_candidate_config(winner, seed)
    w_routing = w_cfg.routing[0].dendrite_routing
    w_ro_mode = w_cfg.readouts[0].mode
    w_k = w_cfg.layers[0].unit.num_dendrites
    w_unit = w_cfg.layers[0].unit

    def _apply(cfg: IntegratedNetworkConfig) -> IntegratedNetworkConfig:
        unit = replace(
            cfg.layers[0].unit,
            num_dendrites=w_k,
            c_dend_pF=w_unit.c_dend_pF,
            g_leak_dend_nS=w_unit.g_leak_dend_nS,
            g_axial_dend_soma_nS=w_unit.g_axial_dend_soma_nS,
        )
        comps = tuple(f"dend_{k}" for k in range(w_k))
        return replace(
            cfg,
            layers=(replace(cfg.layers[0], unit=unit),),
            routing=tuple(replace(r, target_compartments=comps, dendrite_routing=w_routing) for r in cfg.routing),
            readouts=tuple(replace(ro, mode=w_ro_mode) for ro in cfg.readouts),
        )

    # Cap 3 (seed 101): frozen Phase 2 streams (80 train, 80 fresh ID, 80 shifted OOD)
    c3 = _apply(IntegratedNetworkConfig.for_cap3(seed=seed, precision_policy="cpu_float64"))
    net3 = IntegratedLearningNetwork(c3, device="cpu")
    tr3 = _gen_seq_trials(np.random.default_rng(seed + 3100), 80, shifted=False)
    te3_id = _gen_seq_trials(np.random.default_rng(seed + 20300), 80, shifted=False)
    te3_ood = _gen_seq_trials(np.random.default_rng(seed + 20400), 80, shifted=True)
    for sp, y in tr3:
        net3.run_trial(sp, target_y=y, learn=True)
    c3_id = sum(1 for sp, y in te3_id if net3.run_trial(sp, learn=False).pred == y) / len(te3_id)
    c3_ood = sum(1 for sp, y in te3_ood if net3.run_trial(sp, learn=False).pred == y) / len(te3_ood)

    # Cap 5 at 25 / 50 / 100 ms (seed 101): frozen Phase 2 streams
    c5_by_gap: Dict[str, float] = {}
    for g_ms in (25, 50, 100):
        c5 = _apply(IntegratedNetworkConfig.for_cap5(seed=seed, precision_policy="cpu_float64"))
        net5 = IntegratedLearningNetwork(c5, device="cpu")
        tr5 = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5100 + g_ms), 60, gap_ms=float(g_ms))
        te5 = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5300 + g_ms), 60, gap_ms=float(g_ms))
        for sp, y in tr5:
            net5.run_trial(sp, target_y=y, learn=True)
        c5_by_gap[str(g_ms)] = float(sum(1 for sp, y in te5 if net5.run_trial(sp, learn=False).pred == y) / len(te5))

    return {
        "seed": seed,
        "winner": winner,
        "note": "informational single-seed probe; Cap 3/5 inputs have 2 channels, so one_per_dendrite with K=4 leaves dend_2/dend_3 uninnervated",
        "cap3_fresh_id_acc": float(c3_id),
        "cap3_fresh_ood_acc": float(c3_ood),
        "cap5_acc_by_gap_ms": c5_by_gap,
    }


def run_cap3_to_5_nonregression(winner: str, seed: int = 101) -> Dict[str, Any]:
    """Cap 3-5 non-regression: default configs must reproduce the v0.7.2 / Phase 2 10-seed baselines.

    Runs the exact Phase 2 regression workers (frozen v0.7.2 protocols and RNG streams) on the
    default IntegratedNetworkConfig for Cap 3, Cap 4 and Cap 5, sequentially in-process, and
    compares against the published v0.7.2 float64 baselines. Also records an informational
    single-seed probe with the winner's routing applied to Cap 3 / Cap 5.
    """
    import run_v080_phase2_regressions as p2

    seeds = list(SEEDS_10)
    c3 = {s: p2._cap3_worker(("Integrated_Core_A5", s))[2] for s in seeds}
    c4 = dict(p2._cap4_worker(s) for s in seeds)
    c5 = dict(p2._cap5_worker(s) for s in seeds)

    def mean(xs: List[float]) -> float:
        return float(np.mean(xs))

    defaults = {
        "seeds": seeds,
        "cap3": {
            "fresh_id_mean": mean([c3[s]["fresh_id_acc"] for s in seeds]),
            "fresh_ood_mean": mean([c3[s]["fresh_ood_acc"] for s in seeds]),
            "seeds_passed_075": int(sum(1 for s in seeds if c3[s]["passed_075"])),
            "per_seed": {str(s): {"fresh_id_acc": c3[s]["fresh_id_acc"], "fresh_ood_acc": c3[s]["fresh_ood_acc"]} for s in seeds},
        },
        "cap4": {
            "pre_shift_mean": mean([c4[s]["Integrated_STP_AdEx"]["pre_shift_acc"] for s in seeds]),
            "steady_state_mean": mean([c4[s]["Integrated_STP_AdEx"]["steady_state_post_shift_acc"] for s in seeds]),
            "recovery_time_ms_mean": mean([c4[s]["Integrated_STP_AdEx"]["recovery_time_ms"] for s in seeds if c4[s]["Integrated_STP_AdEx"]["recovery_time_ms"] is not None]),
            "seeds_recovered_080": int(sum(1 for s in seeds if c4[s]["Integrated_STP_AdEx"]["recovered_080"])),
            "per_seed": {str(s): {k: c4[s]["Integrated_STP_AdEx"][k] for k in ("pre_shift_acc", "steady_state_post_shift_acc", "recovery_time_ms")} for s in seeds},
        },
        "cap5": {
            f"acc_{g}ms_mean": mean([c5[s]["Integrated_Core_A5"]["by_gap_ms"][str(g)]["test_acc"] for s in seeds])
            for g in (25, 50, 100)
        },
    }
    defaults["cap5"]["per_seed"] = {
        str(s): {str(g): c5[s]["Integrated_Core_A5"]["by_gap_ms"][str(g)]["test_acc"] for g in (25, 50, 100)} for s in seeds
    }
    base = p2.V072_BASELINES
    checks = {
        "cap3_fresh_id": (defaults["cap3"]["fresh_id_mean"], base["cap3"]["fresh_id_mean"]),
        "cap3_fresh_ood": (defaults["cap3"]["fresh_ood_mean"], base["cap3"]["fresh_ood_mean"]),
        "cap4_steady_state": (defaults["cap4"]["steady_state_mean"], base["cap4"]["steady_state_mean"]),
        "cap4_recovery_time_ms": (defaults["cap4"]["recovery_time_ms_mean"], base["cap4"]["recovery_time_ms_mean"]),
        "cap5_25ms": (defaults["cap5"]["acc_25ms_mean"], base["cap5"]["acc_25ms_mean"]),
        "cap5_50ms": (defaults["cap5"]["acc_50ms_mean"], base["cap5"]["acc_50ms_mean"]),
        "cap5_100ms": (defaults["cap5"]["acc_100ms_mean"], base["cap5"]["acc_100ms_mean"]),
    }
    cmp = {k: {"observed": v[0], "v072_baseline": v[1], "exact_match": bool(abs(v[0] - v[1]) < 1e-12)} for k, v in checks.items()}
    defaults["comparison_vs_v072"] = cmp
    defaults["defaults_reproduce_v072"] = bool(all(v["exact_match"] for v in cmp.values()))
    try:
        probe = _winner_mechanism_probe(winner, seed)
    except Exception as exc:  # informational only
        probe = {"error": repr(exc)}
    return {"defaults": defaults, "winner_mechanism_probe": probe}


def _run_batch(conds: Sequence[str], seeds: Sequence[int], workers: int, label: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {"partial_conflict": {}, "full_reversal": {}}
    for regime in ("partial_conflict", "full_reversal"):
        print(f"=== [{label}] regime={regime} ({len(conds)} conds x {len(seeds)} seeds, workers={workers}) ===", flush=True)
        tasks = [(regime, c, s) for c in conds for s in seeds]
        raw: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in conds}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for reg, c, s, rec in ex.map(_eval_one, tasks):
                raw[c][str(s)] = rec
        lin_target = None
        if "ParamMatched_Linear_8p" in raw:
            lin_target = float(np.mean([raw["ParamMatched_Linear_8p"][str(s)]["joint_score"] for s in seeds]))
        for c in conds:
            sm = summarize_condition(regime, raw[c], linear_joint_target=lin_target)
            out[regime][c] = sm
            print(
                f"  [{label:7s}][{regime:16s}] {c:36s} "
                f"T1b={sm['T1_before']['mean']:.4f} "
                f"T2={sm['T2_acquisition']['mean']:.4f} ({sm['seeds_T2_ge_070']:2d}/{sm['n_seeds']}) "
                f"T1a={sm['T1_after']['mean']:.4f} "
                f"J={sm['joint_score']['mean']:.4f} "
                f"F={sm['forgetting']['mean']:.4f} "
                f"PASS={sm['passed_regime_gate']}",
                flush=True,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.8.0 Phase 3B Routing & Readout Fix")
    parser.add_argument("--stage", choices=("dev", "confirm", "all"), default="all")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE3B_ROUTING_RESULTS.json"),
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    payload: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    proto_path = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE3B_ROUTING_PROTOCOL.md"
    proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest() if proto_path.exists() else None
    payload["phase"] = "v0.8.0_phase3b_routing_fix"
    payload["device"] = "cpu_float64"
    payload["protocol_sha256"] = proto_sha

    t0 = time.perf_counter()
    if args.stage in ("dev", "all"):
        dev_res = _run_batch(CANDIDATES, DEV_SEEDS, args.workers, "DEV")
        winner, sel_info = select_winner(dev_res)
        payload["dev_seeds"] = list(DEV_SEEDS)
        payload["dev_results"] = dev_res
        payload["selection"] = sel_info
        print(f"*** DEV SELECTED WINNER: {winner} (min_joint={sel_info['best_min_joint']:.4f}) ***", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.stage in ("confirm", "all"):
        winner = payload["selection"]["selected"]
        confirm_conds = ["ParamMatched_Linear_8p", "R0_Baseline_Modulo"]
        if winner not in confirm_conds:
            confirm_conds.append(winner)
        payload["confirm_seeds"] = list(CONFIRM_SEEDS)
        payload["confirm_results"] = _run_batch(confirm_conds, CONFIRM_SEEDS, args.workers, "CONFIRM")

        hist_conds = ["R0_Baseline_Modulo"] if winner == "R0_Baseline_Modulo" else ["R0_Baseline_Modulo", winner]
        payload["historical_seeds"] = list(HIST_SEEDS)
        payload["historical_results"] = _run_batch(hist_conds, HIST_SEEDS, args.workers, "HIST")
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Checkpoint: saved confirmation + historical results before non-regression", flush=True)

        print(f"=== Running Cap 3-5 single-seed non-regression for {winner} ===", flush=True)
        payload["nonregression_cap3_cap5"] = run_cap3_to_5_nonregression(winner, seed=101)
        print("Non-regression:", payload["nonregression_cap3_cap5"], flush=True)

        payload["total_wall_s"] = time.perf_counter() - t0
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved Phase 3B results to {out_path} in {payload['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
