"""Analyze v0.8.0 Phase 5 development-stage results (seeds 601..605).

Reads docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json and
docs/validation/V0_8_0_PHASE5_DEV_CPU_REF.json and produces:
  1. Batched cuda_float64 vs cpu_float64 cross-check on all overlapping keys.
  2. Per-pair x model summary tables (mean +/- SD) and per-seed breakdowns.
  3. Section 13B Pareto front and development selection diagnostics.
  4. Machine-readable summary JSON for report/draft generation.

Never reads or touches confirmation seeds (701..710).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PAIRS = [
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
]

BASELINES = [
    "Baseline_Linear_Count_8p",
    "Baseline_Linear_TwoWindow_16p",
    "Baseline_MLP_TwoWindow",
    "Baseline_GRU_MeanPool_Audited",
]

UAN_CANDIDATES = [
    "U0_FixedModulo_H0",
    "U1_FixedK4_H1_BranchTie",
    "U2_FixedK4_H3_Shared",
    "U3_FixedK4_H3_BranchConcat",
    "U4_FixedK4_H3_BranchSpecific",
    "U5_RandomK4_H3_BranchConcat",
    "U6_LearnedK4_H3_BranchSpecific",
]

DEV_SEEDS = [601, 602, 603, 604, 605]


def mean_sd(vals: List[float]) -> Tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def fmt_msd(vals: List[float], digits: int = 4) -> str:
    if not vals:
        return "N/A"
    m, sd = mean_sd(vals)
    return f"{m:.{digits}f} +/- {sd:.{digits}f}"


def fmt_e(vals: List[Optional[int]]) -> str:
    n_tot = len(vals)
    reached = [v for v in vals if v is not None]
    if not reached:
        return f"0/{n_tot} (censored)"
    m = statistics.mean(reached)
    return f"{len(reached)}/{n_tot} (mean {m:.1f})"


def model_name(rec: Dict[str, Any]) -> str:
    if "baseline_name" in rec:
        return rec["baseline_name"]
    return rec["config"]["name"]


def load_records(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    recs = data.get("records", {})
    # Safety check: verify no confirmation seeds 701..710 are present
    for k, r in recs.items():
        s = r.get("seeds", {}).get("sweep_seed")
        if s is not None and 701 <= int(s) <= 710:
            raise RuntimeError(f"Confirmation seed {s} detected in {path}! Aborting.")
    return recs


def index_records(recs: Dict[str, Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    idx: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for rec in recs.values():
        pair = rec["pair_id"]
        name = model_name(rec)
        seed = int(rec["seeds"]["sweep_seed"])
        idx[(pair, name, seed)] = rec
    return idx


def cross_check_cpu_ref(
    cuda_idx: Dict[Tuple[str, str, int], Dict[str, Any]],
    cpu_idx: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    scalar_metrics = [
        "acc_a_before", "acc_a_after", "forgetting",
        "acc_b_ab", "acc_b_scratch", "acc_b_reset", "acc_b_frozen_shared",
        "joint", "aulc_ab", "aulc_scratch", "aulc_reset", "aulc_frozen_shared",
        "delta_b_final", "delta_aulc", "delta_vs_reset_aulc",
    ]
    ctx_metrics = [
        "acc_a_oracle", "acc_b_oracle", "acc_a_inferred", "acc_b_inferred",
        "context_id_acc_a", "context_id_acc_b", "acc_unknown", "acc_transition",
        "context_id_acc_transition",
    ]
    route_metrics = ["entropy_after_b", "l1_shift_a_to_b", "init_l1_shift"]

    overlap = sorted(set(cuda_idx.keys()) & set(cpu_idx.keys()))
    uan_overlap = [k for k in overlap if k[1].startswith("U")]
    rows = []
    max_scalar_diff = 0.0
    max_ctx_diff = 0.0
    max_route_diff = 0.0
    exact_matches = 0

    for key in uan_overlap:
        r_cu = cuda_idx[key]
        r_cp = cpu_idx[key]
        diffs: Dict[str, float] = {}
        for m in scalar_metrics:
            d = abs(float(r_cu[m]) - float(r_cp[m]))
            if d > 0.0:
                diffs[m] = d
            max_scalar_diff = max(max_scalar_diff, d)
        for m in ctx_metrics:
            d = abs(float(r_cu["context_eval"][m]) - float(r_cp["context_eval"][m]))
            if d > 0.0:
                diffs[f"ctx.{m}"] = d
            max_ctx_diff = max(max_ctx_diff, d)
        for m in route_metrics:
            d = abs(float(r_cu["routing_metrics"][m]) - float(r_cp["routing_metrics"][m]))
            if d > 0.0:
                diffs[f"route.{m}"] = d
            max_route_diff = max(max_route_diff, d)
        # Check curves and E_tau
        for ck in ["curve_ab", "curve_scratch", "curve_reset", "curve_frozen_shared"]:
            for t in ["0", "20", "40", "60"]:
                d = abs(float(r_cu[ck][t]) - float(r_cp[ck][t]))
                if d > 0.0:
                    diffs[f"{ck}[{t}]"] = d
                max_scalar_diff = max(max_scalar_diff, d)
        for ek in ["e70_ab", "e70_scratch", "e80_ab", "e80_scratch"]:
            if r_cu[ek] != r_cp[ek]:
                diffs[ek] = -1.0

        is_exact = (len(diffs) == 0)
        if is_exact:
            exact_matches += 1
        rows.append({
            "pair": key[0],
            "model": key[1],
            "seed": key[2],
            "exact_match": is_exact,
            "max_diff": max((v for v in diffs.values() if v >= 0), default=0.0),
            "diffs": diffs,
            "cuda_wall_s": r_cu["runtime"]["total_wall_s"],
            "cpu_wall_s": r_cp["runtime"]["total_wall_s"],
        })

    return {
        "n_uan_overlap": len(uan_overlap),
        "n_exact_matches": exact_matches,
        "max_scalar_diff": max_scalar_diff,
        "max_ctx_diff": max_ctx_diff,
        "max_route_diff": max_route_diff,
        "rows": rows,
    }


def summarize_pair_model(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    r0 = recs[0]
    acc = r0["accounting"]
    rt0 = r0["runtime"]
    is_uan = r0["model_family"] == "UAN_online_float64"

    def col(k: str) -> List[float]:
        return [float(r[k]) for r in recs]

    e70_ab = [r["e70_ab"] for r in recs]
    e70_sc = [r["e70_scratch"] for r in recs]
    e80_ab = [r["e80_ab"] for r in recs]
    e80_sc = [r["e80_scratch"] for r in recs]
    de70 = [
        (r["e70_scratch"] - r["e70_ab"])
        for r in recs
        if r["e70_scratch"] is not None and r["e70_ab"] is not None
    ]
    de80 = [
        (r["e80_scratch"] - r["e80_ab"])
        for r in recs
        if r["e80_scratch"] is not None and r["e80_ab"] is not None
    ]

    out: Dict[str, Any] = {
        "n_seeds": len(recs),
        "seeds": [int(r["seeds"]["sweep_seed"]) for r in recs],
        "model_family": r0["model_family"],
        "stored_params": acc["stored_trainable_params"],
        "functional_dof": acc["functional_dof"],
        "extra_state_scalars": acc.get("extra_state_scalars", 0),
        "directed_edges": acc.get("directed_edges", acc["stored_trainable_params"]),
        "compartments": acc.get("compartments", 0),
        "training_procedure": rt0["training_procedure"],
        "precision_mode": rt0["precision_mode"],
        "wall_s_mean": mean_sd([r["runtime"]["total_wall_s"] for r in recs])[0],
        "wall_s_sd": mean_sd([r["runtime"]["total_wall_s"] for r in recs])[1],
        "inf_ms_mean": mean_sd([r["runtime"]["inference_ms_per_trial"] for r in recs])[0],
        "neg_transfer_count": sum(1 for r in recs if r["negative_transfer"]),
        "e70_ab": e70_ab,
        "e70_scratch": e70_sc,
        "e80_ab": e80_ab,
        "e80_scratch": e80_sc,
        "delta_e70_paired": de70,
        "delta_e80_paired": de80,
    }
    for k in [
        "acc_a_before", "acc_a_after", "forgetting",
        "acc_b_ab", "acc_b_scratch", "acc_b_reset", "acc_b_frozen_shared",
        "joint", "aulc_ab", "aulc_scratch", "aulc_reset", "aulc_frozen_shared",
        "delta_b_final", "delta_aulc", "delta_vs_reset_aulc",
    ]:
        m, sd = mean_sd(col(k))
        out[f"{k}_mean"] = m
        out[f"{k}_sd"] = sd

    if is_uan:
        for ck in [
            "acc_a_oracle", "acc_b_oracle", "acc_a_inferred", "acc_b_inferred",
            "context_id_acc_a", "context_id_acc_b", "acc_unknown", "acc_transition",
            "context_id_acc_transition",
        ]:
            m, sd = mean_sd([float(r["context_eval"][ck]) for r in recs])
            out[f"ctx_{ck}_mean"] = m
            out[f"ctx_{ck}_sd"] = sd
        out["ctx_inferred_mean_ab"] = 0.5 * (out["ctx_acc_a_inferred_mean"] + out["ctx_acc_b_inferred_mean"])
        out["ctx_oracle_mean_ab"] = 0.5 * (out["ctx_acc_a_oracle_mean"] + out["ctx_acc_b_oracle_mean"])
        for rk in ["entropy_after_b", "l1_shift_a_to_b", "init_l1_shift"]:
            m, sd = mean_sd([float(r["routing_metrics"][rk]) for r in recs])
            out[f"route_{rk}_mean"] = m
            out[f"route_{rk}_sd"] = sd

    return out


def pareto_front(items: List[Dict[str, Any]], max_keys: List[str], min_keys: List[str]) -> List[str]:
    """Return names of non-dominated items (maximize max_keys, minimize min_keys)."""
    front = []
    for i, a in enumerate(items):
        dominated = False
        for j, b in enumerate(items):
            if i == j:
                continue
            ge_all = all(b[k] >= a[k] - 1e-12 for k in max_keys) and all(b[k] <= a[k] + 1e-12 for k in min_keys)
            gt_one = any(b[k] > a[k] + 1e-12 for k in max_keys) or any(b[k] < a[k] - 1e-12 for k in min_keys)
            if ge_all and gt_one:
                dominated = True
                break
        if not dominated:
            front.append(a["name"])
    return front



def render_markdown_tables(
    cuda_idx: Dict[Tuple[str, str, int], Dict[str, Any]],
    summary: Dict[str, Dict[str, Any]],
    xcheck: Dict[str, Any],
    uan_agg: List[Dict[str, Any]],
    pareto_cross: List[str],
    pareto_per_pair: Dict[str, List[str]],
) -> str:
    lines: List[str] = []
    lines.append("## Automated Cross-Check Table (Batched `cuda_float64` vs `cpu_float64` Reference)")
    lines.append("")
    lines.append(
        f"- Overlapping UAN records: **{xcheck['n_uan_overlap']}**, "
        f"exact matches: **{xcheck['n_exact_matches']}/{xcheck['n_uan_overlap']}**, "
        f"max scalar diff: `{xcheck['max_scalar_diff']:.3e}`, "
        f"max context diff: `{xcheck['max_ctx_diff']:.3e}`, "
        f"max routing diff: `{xcheck['max_route_diff']:.3e}`."
    )
    lines.append("")
    if xcheck["rows"]:
        lines.append("| Pair | Candidate | Seed | Exact Match | Max Diff | Batched CUDA Wall (s) | CPU f64 Wall (s) |")
        lines.append("|---|---|---:|---|---:|---:|---:|")
        for r in xcheck["rows"]:
            lines.append(
                f"| `{r['pair']}` | `{r['model']}` | {r['seed']} | "
                f"{'YES' if r['exact_match'] else 'NO'} | `{r['max_diff']:.3e}` | "
                f"{r['cuda_wall_s']:.1f} | {r['cpu_wall_s']:.1f} |"
            )
        lines.append("")

    for pair in PAIRS:
        lines.append(f"## Pair Summary: `{pair}` (Dev Seeds 601-605, Mean +/- SD)")
        lines.append("")
        lines.append("### Transfer, Retention, and Learning-Curve Metrics")
        lines.append("")
        lines.append(
            "| Model | Stored Params | Func DoF | A0 (Before B) | A1 (After B) | B (A->B) | B (Scratch) | "
            "B (Reset) | B (Frozen) | Delta B_final | Delta AULC | Delta vs Reset | E_70 (A->B / Sc) | "
            "E_80 (A->B / Sc) | Joint | NegT |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|")
        for name in BASELINES + UAN_CANDIDATES:
            if name not in summary[pair]:
                continue
            sm = summary[pair][name]
            e70_s = f"{fmt_e(sm['e70_ab'])} / {fmt_e(sm['e70_scratch'])}"
            e80_s = f"{fmt_e(sm['e80_ab'])} / {fmt_e(sm['e80_scratch'])}"
            lines.append(
                f"| `{name}` | {sm['stored_params']} | {sm['functional_dof']} | "
                f"{sm['acc_a_before_mean']:.4f} +/- {sm['acc_a_before_sd']:.4f} | "
                f"{sm['acc_a_after_mean']:.4f} +/- {sm['acc_a_after_sd']:.4f} | "
                f"{sm['acc_b_ab_mean']:.4f} +/- {sm['acc_b_ab_sd']:.4f} | "
                f"{sm['acc_b_scratch_mean']:.4f} +/- {sm['acc_b_scratch_sd']:.4f} | "
                f"{sm['acc_b_reset_mean']:.4f} +/- {sm['acc_b_reset_sd']:.4f} | "
                f"{sm['acc_b_frozen_shared_mean']:.4f} +/- {sm['acc_b_frozen_shared_sd']:.4f} | "
                f"{sm['delta_b_final_mean']:+.4f} +/- {sm['delta_b_final_sd']:.4f} | "
                f"{sm['delta_aulc_mean']:+.4f} +/- {sm['delta_aulc_sd']:.4f} | "
                f"{sm['delta_vs_reset_aulc_mean']:+.4f} +/- {sm['delta_vs_reset_aulc_sd']:.4f} | "
                f"{e70_s} | {e80_s} | "
                f"{sm['joint_mean']:.4f} +/- {sm['joint_sd']:.4f} | {sm['neg_transfer_count']}/{sm['n_seeds']} |"
            )
        lines.append("")

        lines.append("### Context Inference & Routing Utilization (UAN Candidates)")
        lines.append("")
        lines.append(
            "| Candidate | Acc A Oracle | Acc B Oracle | Acc A Inferred | Acc B Inferred | "
            "CtxID A | CtxID B | Acc Unknown | Acc Transition | CtxID Trans | "
            "Route Entropy | Route L1 (A->B) | Route L1 (Init) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in UAN_CANDIDATES:
            if name not in summary[pair]:
                continue
            sm = summary[pair][name]
            lines.append(
                f"| `{name}` | "
                f"{sm['ctx_acc_a_oracle_mean']:.4f} | {sm['ctx_acc_b_oracle_mean']:.4f} | "
                f"{sm['ctx_acc_a_inferred_mean']:.4f} | {sm['ctx_acc_b_inferred_mean']:.4f} | "
                f"{sm['ctx_context_id_acc_a_mean']:.4f} | {sm['ctx_context_id_acc_b_mean']:.4f} | "
                f"{sm['ctx_acc_unknown_mean']:.4f} | {sm['ctx_acc_transition_mean']:.4f} | "
                f"{sm['ctx_context_id_acc_transition_mean']:.4f} | "
                f"{sm['route_entropy_after_b_mean']:.4f} | {sm['route_l1_shift_a_to_b_mean']:.4f} | "
                f"{sm['route_init_l1_shift_mean']:.4f} |"
            )
        lines.append("")

        lines.append("### Per-Seed Breakdown (Seeds 601-605)")
        lines.append("")
        lines.append("| Model | Seed | A0 | A1 | B_ab | B_sc | B_rst | B_frz | dAULC | Joint | E70_ab/sc | E80_ab/sc | NegT |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for name in BASELINES + UAN_CANDIDATES:
            for s in DEV_SEEDS:
                if (pair, name, s) not in cuda_idx:
                    continue
                r = cuda_idx[(pair, name, s)]
                lines.append(
                    f"| `{name}` | {s} | {r['acc_a_before']:.3f} | {r['acc_a_after']:.3f} | "
                    f"{r['acc_b_ab']:.3f} | {r['acc_b_scratch']:.3f} | {r['acc_b_reset']:.3f} | "
                    f"{r['acc_b_frozen_shared']:.3f} | {r['delta_aulc']:+.3f} | {r['joint']:.3f} | "
                    f"{r['e70_ab']}/{r['e70_scratch']} | {r['e80_ab']}/{r['e80_scratch']} | "
                    f"{'Y' if r['negative_transfer'] else 'N'} |"
                )
        lines.append("")

    lines.append("## Accounting & Runtime Summary (Procedures Reported Separately)")
    lines.append("")
    lines.append(
        "| Model | Procedure & Precision | Stored Params | Func DoF | Directed Edges | "
        "Compartments | Extra State | Mean Wall/Seed (s) | Mean Inference (ms/trial) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in BASELINES + UAN_CANDIDATES:
        ps = [summary[p][name] for p in PAIRS if name in summary[p]]
        if not ps:
            continue
        sm0 = ps[0]
        wall_m = statistics.mean(x["wall_s_mean"] for x in ps)
        inf_m = statistics.mean(x["inf_ms_mean"] for x in ps)
        lines.append(
            f"| `{name}` | `{sm0['training_procedure']}` (`{sm0['precision_mode']}`) | "
            f"{sm0['stored_params']} | {sm0['functional_dof']} | {sm0['directed_edges']} | "
            f"{sm0['compartments']} | {sm0['extra_state_scalars']} | {wall_m:.2f} | {inf_m:.4f} |"
        )
    lines.append("")

    lines.append("## Cross-Pair UAN Aggregate & Pareto Front (Section 13B)")
    lines.append("")
    lines.append(
        "| Candidate | Stored Params | Func DoF | Extra State | Mean B_ab | Mean Delta AULC | "
        "Mean Delta B | Mean A1 | Mean Joint | Mean Ctx Inferred | Total NegT (/15) | Pareto (Cross-Pair) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for u in uan_agg:
        is_p = "YES" if u["name"] in pareto_cross else "no"
        lines.append(
            f"| `{u['name']}` | {u['stored_params']} | {u['functional_dof']} | "
            f"{u['extra_state_scalars']} | {u['mean_acc_b_ab']:.4f} | {u['mean_delta_aulc']:+.4f} | "
            f"{u['mean_delta_b_final']:+.4f} | {u['mean_acc_a_after']:.4f} | "
            f"{u['mean_joint']:.4f} | {u['mean_ctx_inferred']:.4f} | {u['total_neg_transfer']} | {is_p} |"
        )
    lines.append("")
    lines.append("Per-pair Pareto fronts:")
    for pair in PAIRS:
        lines.append(f"- `{pair}`: " + ", ".join(f"`{x}`" for x in pareto_per_pair.get(pair, [])))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-json", type=Path, default=Path("docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json"))
    parser.add_argument("--cpu-json", type=Path, default=Path("docs/validation/V0_8_0_PHASE5_DEV_CPU_REF.json"))
    parser.add_argument("--out-json", type=Path, default=Path("docs/validation/V0_8_0_PHASE5_DEV_SUMMARY.json"))
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    cuda_recs = load_records(args.dev_json)
    cpu_recs = load_records(args.cpu_json) if args.cpu_json.exists() else {}
    cuda_idx = index_records(cuda_recs)
    cpu_idx = index_records(cpu_recs)

    print(f"Loaded {len(cuda_recs)} dev records from {args.dev_json}")
    print(f"Loaded {len(cpu_recs)} cpu ref records from {args.cpu_json}")

    # 1. Cross-check
    xcheck = cross_check_cpu_ref(cuda_idx, cpu_idx)
    print(
        f"\n=== CPU REF CROSS-CHECK ===\n"
        f"UAN overlap: {xcheck['n_uan_overlap']}, exact matches: {xcheck['n_exact_matches']}, "
        f"max_scalar_diff: {xcheck['max_scalar_diff']:.3e}, "
        f"max_ctx_diff: {xcheck['max_ctx_diff']:.3e}, "
        f"max_route_diff: {xcheck['max_route_diff']:.3e}"
    )

    # 2. Summaries per pair x model
    summary: Dict[str, Dict[str, Any]] = {}
    for pair in PAIRS:
        summary[pair] = {}
        print(f"\n=== {pair} ===")
        header = (
            f"{'Model':<32} {'P/DoF':>8} {'A0':>6} {'A1':>6} {'B_ab':>6} {'B_sc':>6} "
            f"{'B_rst':>6} {'B_frz':>6} {'dAULC':>7} {'Joint':>6} {'NegT':>4} {'CtxInf':>6} {'Wall_s':>6}"
        )
        print(header)
        print("-" * len(header))
        for name in BASELINES + UAN_CANDIDATES:
            recs = [cuda_idx[(pair, name, s)] for s in DEV_SEEDS if (pair, name, s) in cuda_idx]
            if not recs:
                continue
            sm = summarize_pair_model(recs)
            summary[pair][name] = sm
            ctx_inf = f"{sm['ctx_inferred_mean_ab']:.3f}" if "ctx_inferred_mean_ab" in sm else "  N/A"
            print(
                f"{name:<32} {sm['stored_params']:>3}/{sm['functional_dof']:<4} "
                f"{sm['acc_a_before_mean']:>6.3f} {sm['acc_a_after_mean']:>6.3f} "
                f"{sm['acc_b_ab_mean']:>6.3f} {sm['acc_b_scratch_mean']:>6.3f} "
                f"{sm['acc_b_reset_mean']:>6.3f} {sm['acc_b_frozen_shared_mean']:>6.3f} "
                f"{sm['delta_aulc_mean']:>+7.3f} {sm['joint_mean']:>6.3f} "
                f"{sm['neg_transfer_count']:>4d} {ctx_inf:>6} {sm['wall_s_mean']:>6.1f}"
            )

    # 3. Cross-pair UAN aggregate & Pareto front
    uan_agg: List[Dict[str, Any]] = []
    for name in UAN_CANDIDATES:
        ps = [summary[p][name] for p in PAIRS if name in summary[p]]
        if len(ps) < len(PAIRS):
            continue
        uan_agg.append({
            "name": name,
            "stored_params": ps[0]["stored_params"],
            "functional_dof": ps[0]["functional_dof"],
            "extra_state_scalars": ps[0]["extra_state_scalars"],
            "compartments": ps[0]["compartments"],
            "mean_acc_b_ab": statistics.mean(x["acc_b_ab_mean"] for x in ps),
            "mean_delta_aulc": statistics.mean(x["delta_aulc_mean"] for x in ps),
            "mean_delta_b_final": statistics.mean(x["delta_b_final_mean"] for x in ps),
            "mean_joint": statistics.mean(x["joint_mean"] for x in ps),
            "mean_acc_a_after": statistics.mean(x["acc_a_after_mean"] for x in ps),
            "mean_ctx_inferred": statistics.mean(x["ctx_inferred_mean_ab"] for x in ps),
            "mean_wall_s": statistics.mean(x["wall_s_mean"] for x in ps),
            "total_neg_transfer": sum(x["neg_transfer_count"] for x in ps),
        })

    pareto_cap_pars = pareto_front(
        uan_agg,
        max_keys=["mean_acc_b_ab", "mean_delta_aulc", "mean_joint", "mean_ctx_inferred"],
        min_keys=["stored_params", "functional_dof", "extra_state_scalars"],
    ) if uan_agg else []

    pareto_per_pair: Dict[str, List[str]] = {}
    for pair in PAIRS:
        items = []
        for name in UAN_CANDIDATES:
            if name not in summary[pair]:
                continue
            sm = summary[pair][name]
            items.append({
                "name": name,
                "stored_params": sm["stored_params"],
                "functional_dof": sm["functional_dof"],
                "extra_state_scalars": sm["extra_state_scalars"],
                "acc_b_ab": sm["acc_b_ab_mean"],
                "delta_aulc": sm["delta_aulc_mean"],
                "joint": sm["joint_mean"],
                "ctx_inferred": sm["ctx_inferred_mean_ab"],
            })
        pareto_per_pair[pair] = pareto_front(
            items,
            max_keys=["acc_b_ab", "delta_aulc", "joint", "ctx_inferred"],
            min_keys=["stored_params", "functional_dof", "extra_state_scalars"],
        ) if items else []

    if uan_agg:
        print("\n=== CROSS-PAIR UAN AGGREGATE ===")
        for u in uan_agg:
            flag = " [PARETO]" if u["name"] in pareto_cap_pars else ""
            print(
                f"{u['name']:<32} P={u['stored_params']:>3} DoF={u['functional_dof']:>3} "
                f"State={u['extra_state_scalars']:>3} B_ab={u['mean_acc_b_ab']:.3f} "
                f"dAULC={u['mean_delta_aulc']:+.3f} Joint={u['mean_joint']:.3f} "
                f"CtxInf={u['mean_ctx_inferred']:.3f} NegT={u['total_neg_transfer']}{flag}"
            )

    payload = {
        "n_dev_records": len(cuda_recs),
        "n_cpu_ref_records": len(cpu_recs),
        "cross_check": xcheck,
        "summary": summary,
        "uan_aggregate": uan_agg,
        "pareto_cross_pair": pareto_cap_pars,
        "pareto_per_pair": pareto_per_pair,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote summary to {args.out_json}")
    if args.out_md is not None:
        md = render_markdown_tables(cuda_idx, summary, xcheck, uan_agg, pareto_cap_pars, pareto_per_pair)
        args.out_md.write_text(md, encoding="utf-8")
        print(f"Wrote markdown tables to {args.out_md}")


if __name__ == "__main__":
    main()
