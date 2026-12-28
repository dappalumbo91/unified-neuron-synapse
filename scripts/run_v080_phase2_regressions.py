"""v0.8.0 Phase 2: Integrated Core Regression Suite (Capabilities 3, 4, and 5).

Runs the exact v0.7.2 protocols and frozen RNG streams through the new configuration-driven
IntegratedLearningNetwork in verified cpu_float64, preserving individual mechanism
configurations as controlled ablations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse import IntegratedLearningNetwork, IntegratedNetworkConfig
from run_v070_caps_3_5_6_7 import SEEDS_10, _gen_delayed_assoc_trials, _gen_seq_trials, summarize
from run_v071_wp3_adaptation_remediation import _gen_wp3_adaptation_dataset

# Frozen v0.7.2 published baselines (for side-by-side comparison; never modified)
V072_BASELINES: Dict[str, Any] = {
    "cap3": {"fresh_id_mean": 0.91625, "fresh_ood_mean": 0.8925, "seeds_passed_075": 8},
    "cap4": {"pre_shift_mean": 0.9875, "steady_state_mean": 0.9983333333333333, "recovery_time_ms_mean": 24.0, "seeds_recovered_080": 10},
    "cap5": {"acc_25ms_mean": 0.9616666666666667, "acc_50ms_mean": 0.9516666666666668, "acc_100ms_mean": 0.9466666666666667, "seeds_ge_075_all_gaps": 10},
}


# ---------------------------------------------------------------------------
# Cap 3: A5 STDP Regression (10 seeds, fresh held-out streams)
# ---------------------------------------------------------------------------


def _cap3_worker(args: Tuple[str, int]) -> Tuple[str, int, Dict[str, Any]]:
    cond, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    tr = _gen_seq_trials(np.random.default_rng(seed + 3100), 80, shifted=False)
    va = _gen_seq_trials(np.random.default_rng(seed + 3200), 40, shifted=False)
    te_id = _gen_seq_trials(np.random.default_rng(seed + 20300), 80, shifted=False)
    te_ood = _gen_seq_trials(np.random.default_rng(seed + 20400), 80, shifted=True)

    if cond == "Integrated_Core_A5":
        cfg = IntegratedNetworkConfig.for_cap3(
            seed=seed, compartmental=True, a5_enabled=True, stp_enabled=True,
            adex_enabled=True, op4a_enabled=False, op4b_enabled=False, precision_policy="cpu_float64",
        )
    elif cond == "Integrated_Core_A5_OP4ab":
        cfg = IntegratedNetworkConfig.for_cap3(
            seed=seed, compartmental=True, a5_enabled=True, stp_enabled=True,
            adex_enabled=True, op4a_enabled=True, op4b_enabled=True, precision_policy="cpu_float64",
        )
    elif cond == "Ablation_A5_Off":
        cfg = IntegratedNetworkConfig.for_cap3(
            seed=seed, compartmental=True, a5_enabled=False, stp_enabled=True,
            adex_enabled=True, op4a_enabled=False, op4b_enabled=False, precision_policy="cpu_float64",
        )
    else:
        raise ValueError(f"Unknown Cap 3 condition {cond!r}")

    net = IntegratedLearningNetwork(cfg, device="cpu")
    acc_info = net.accounting().to_dict()

    if cfg.plasticity.a5_enabled:
        for sp, y in tr:
            net.run_trial(sp, target_y=y, learn=True)

    val_acc = sum(1 for sp, y in va if net.run_trial(sp, learn=False).pred == y) / len(va)
    id_acc = sum(1 for sp, y in te_id if net.run_trial(sp, learn=False).pred == y) / len(te_id)
    ood_acc = sum(1 for sp, y in te_ood if net.run_trial(sp, learn=False).pred == y) / len(te_ood)

    return cond, seed, {
        "val_acc": float(val_acc),
        "fresh_id_acc": float(id_acc),
        "fresh_ood_acc": float(ood_acc),
        "passed_075": bool(id_acc > 0.75 and ood_acc > 0.75),
        "accounting": acc_info,
        "wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Cap 4: STP-AdEx Fast Adaptation Regression (10 seeds, fresh streams)
# ---------------------------------------------------------------------------


def _eval_cap4_config(
    cfg: IntegratedNetworkConfig,
    sp_tr: np.ndarray,
    y_tr_pre: np.ndarray,
    sp_te: np.ndarray,
    y_te_pre: np.ndarray,
    y_te_post: np.ndarray,
    win_idx_te: np.ndarray,
    T_pre: int = 200,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    net = IntegratedLearningNetwork(cfg, device="cpu")
    acc_info = net.accounting().to_dict()

    spk_tr = net.run_adaptation_stream(sp_tr[:, :T_pre, :])
    tr_cnt = spk_tr[:, 100:180].sum(axis=1)
    best_th, best_acc = 0.5, -1.0
    for th in np.arange(0.5, float(tr_cnt.max()) + 1.5, 1.0):
        a = float(np.mean((tr_cnt >= th).astype(np.int64) == y_tr_pre))
        if a > best_acc:
            best_acc = a
            best_th = float(th)

    spk_te = net.run_adaptation_stream(sp_te)
    pre_cnt_te = spk_te[:, 100:180].sum(axis=1)
    pre_acc = float(np.mean((pre_cnt_te >= best_th).astype(np.int64) == y_te_pre))

    traj: List[float] = []
    for w in range(5):
        m = win_idx_te == w
        a = T_pre + w * 80
        cnt = spk_te[m, a : a + 80].sum(axis=1)
        traj.append(float(np.mean((cnt >= best_th).astype(np.int64) == y_te_post[m])))

    imm_acc = traj[0]
    ss_acc = float(np.mean(traj[2:]))
    cum_err = float(1.0 - np.mean(traj))
    rec_time_ms = None
    for w, acc_w in enumerate(traj):
        if acc_w >= 0.80:
            rec_time_ms = float((w + 0.5) * 40.0)
            break

    return {
        "calibrated_threshold_spikes": best_th,
        "pre_shift_acc": pre_acc,
        "immediate_post_shift_acc": imm_acc,
        "steady_state_post_shift_acc": ss_acc,
        "recovery_trajectory": traj,
        "recovery_time_ms": rec_time_ms,
        "cumulative_post_shift_error": cum_err,
        "recovered_080": bool(ss_acc >= 0.80),
        "accounting": acc_info,
        "wall_s": time.perf_counter() - t0,
    }


def _cap4_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    sp_tr, y_tr_pre, _, _ = _gen_wp3_adaptation_dataset(np.random.default_rng(seed + 24100))
    sp_te, y_te_pre, y_te_post, win_idx_te = _gen_wp3_adaptation_dataset(np.random.default_rng(seed + 24200))

    cfg_stp = IntegratedNetworkConfig.for_cap4(
        seed=seed, stp_enabled=True, adex_enabled=True, compartmental=True, precision_policy="cpu_float64"
    )
    cfg_fix = IntegratedNetworkConfig.for_cap4(
        seed=seed, stp_enabled=False, adex_enabled=False, compartmental=True, precision_policy="cpu_float64"
    )
    return seed, {
        "Integrated_STP_AdEx": _eval_cap4_config(cfg_stp, sp_tr, y_tr_pre, sp_te, y_te_pre, y_te_post, win_idx_te),
        "Ablation_Fixed": _eval_cap4_config(cfg_fix, sp_tr, y_tr_pre, sp_te, y_te_pre, y_te_post, win_idx_te),
    }


# ---------------------------------------------------------------------------
# Cap 5: Delayed Association Regression (25 / 50 / 100 ms, 10 seeds)
# ---------------------------------------------------------------------------


def _cap5_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    gaps = [25, 50, 100]
    conds = {
        "Integrated_Core_A5": dict(a5_enabled=True, stp_enabled=True, adex_enabled=True),
        "Ablation_STP_Only": dict(a5_enabled=False, stp_enabled=True, adex_enabled=True),
        "Ablation_Fixed": dict(a5_enabled=False, stp_enabled=False, adex_enabled=True),
    }
    res: Dict[str, Any] = {c: {"by_gap_ms": {}} for c in conds}

    for g_ms in gaps:
        tr = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5100 + g_ms), 60, gap_ms=float(g_ms))
        va = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5200 + g_ms), 30, gap_ms=float(g_ms))
        te = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5300 + g_ms), 60, gap_ms=float(g_ms))

        for cname, kwargs in conds.items():
            t0 = time.perf_counter()
            cfg = IntegratedNetworkConfig.for_cap5(
                seed=seed, compartmental=True, op4a_enabled=False, op4b_enabled=False,
                precision_policy="cpu_float64", **kwargs,
            )
            net = IntegratedLearningNetwork(cfg, device="cpu")
            acc_info = net.accounting().to_dict()
            if cfg.plasticity.a5_enabled:
                for sp, y in tr:
                    net.run_trial(sp, target_y=y, learn=True)
            val_acc = sum(1 for sp, y in va if net.run_trial(sp, learn=False).pred == y) / len(va)
            test_acc = sum(1 for sp, y in te if net.run_trial(sp, learn=False).pred == y) / len(te)
            res[cname]["by_gap_ms"][str(g_ms)] = {
                "val_acc": float(val_acc),
                "test_acc": float(test_acc),
                "accounting": acc_info,
                "wall_s": time.perf_counter() - t0,
            }
    return seed, res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    t0_all = time.perf_counter()

    # --- Cap 3 ---
    cap3_conds = ["Integrated_Core_A5", "Integrated_Core_A5_OP4ab", "Ablation_A5_Off"]
    print(f"[Phase 2 Cap 3] Running {len(cap3_conds)} conditions x 10 seeds (workers={args.workers})...", flush=True)
    cap3_raw: Dict[str, Dict[str, Any]] = {c: {} for c in cap3_conds}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for cond, seed, rec in ex.map(_cap3_worker, [(c, s) for c in cap3_conds for s in SEEDS_10]):
            cap3_raw[cond][str(seed)] = rec
            if cond == "Integrated_Core_A5":
                print(f"  [Cap 3 {cond}] seed {seed}: ID={rec['fresh_id_acc']:.3f} OOD={rec['fresh_ood_acc']:.3f}", flush=True)

    cap3_summary: Dict[str, Any] = {}
    for c in cap3_conds:
        ps = cap3_raw[c]
        id_s = summarize([ps[str(s)]["fresh_id_acc"] for s in SEEDS_10])
        ood_s = summarize([ps[str(s)]["fresh_ood_acc"] for s in SEEDS_10])
        n_pass = int(sum(1 for s in SEEDS_10 if ps[str(s)]["passed_075"]))
        passed = bool(id_s["mean"] >= 0.85 and ood_s["mean"] >= 0.80 and n_pass >= 8)
        cap3_summary[c] = {
            "accounting": ps["101"]["accounting"],
            "fresh_id_acc": id_s,
            "fresh_ood_acc": ood_s,
            "seeds_passed_075": n_pass,
            "passed_regression": passed,
            "delta_vs_v072_id": float(id_s["mean"] - V072_BASELINES["cap3"]["fresh_id_mean"]),
            "delta_vs_v072_ood": float(ood_s["mean"] - V072_BASELINES["cap3"]["fresh_ood_mean"]),
            "per_seed": {str(s): {k: v for k, v in ps[str(s)].items() if k != "accounting"} for s in SEEDS_10},
        }
    cap3_passed = cap3_summary["Integrated_Core_A5"]["passed_regression"]
    print(
        f"  [Cap 3 Summary] Integrated_Core_A5: ID={cap3_summary['Integrated_Core_A5']['fresh_id_acc']['mean']:.4f} "
        f"OOD={cap3_summary['Integrated_Core_A5']['fresh_ood_acc']['mean']:.4f} "
        f"({cap3_summary['Integrated_Core_A5']['seeds_passed_075']}/10) -> PASS={cap3_passed}",
        flush=True,
    )

    # --- Cap 4 ---
    print(f"[Phase 2 Cap 4] Running 2 conditions x 10 seeds (workers={args.workers})...", flush=True)
    cap4_raw: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for seed, rec in ex.map(_cap4_worker, SEEDS_10):
            cap4_raw[str(seed)] = rec
            u = rec["Integrated_STP_AdEx"]
            print(f"  [Cap 4] seed {seed}: pre={u['pre_shift_acc']:.3f} imm={u['immediate_post_shift_acc']:.3f} ss={u['steady_state_post_shift_acc']:.3f}", flush=True)

    cap4_summary: Dict[str, Any] = {}
    for mode in ("Integrated_STP_AdEx", "Ablation_Fixed"):
        rec_times = [cap4_raw[str(s)][mode]["recovery_time_ms"] for s in SEEDS_10 if cap4_raw[str(s)][mode]["recovery_time_ms"] is not None]
        cap4_summary[mode] = {
            "accounting": cap4_raw["101"][mode]["accounting"],
            "pre_shift_acc": summarize([cap4_raw[str(s)][mode]["pre_shift_acc"] for s in SEEDS_10]),
            "immediate_post_shift_acc": summarize([cap4_raw[str(s)][mode]["immediate_post_shift_acc"] for s in SEEDS_10]),
            "steady_state_post_shift_acc": summarize([cap4_raw[str(s)][mode]["steady_state_post_shift_acc"] for s in SEEDS_10]),
            "cumulative_post_shift_error": summarize([cap4_raw[str(s)][mode]["cumulative_post_shift_error"] for s in SEEDS_10]),
            "recovery_time_ms": summarize(rec_times) if rec_times else None,
            "seeds_recovered_080": int(sum(1 for s in SEEDS_10 if cap4_raw[str(s)][mode]["recovered_080"])),
            "per_seed": {str(s): {k: v for k, v in cap4_raw[str(s)][mode].items() if k != "accounting"} for s in SEEDS_10},
        }
    u4 = cap4_summary["Integrated_STP_AdEx"]
    n4 = cap4_summary["Ablation_Fixed"]
    cap4_margin = float(u4["steady_state_post_shift_acc"]["mean"] - n4["steady_state_post_shift_acc"]["mean"])
    cap4_passed = bool(
        u4["pre_shift_acc"]["mean"] >= 0.85
        and u4["steady_state_post_shift_acc"]["mean"] >= 0.80
        and cap4_margin >= 0.15
        and u4["seeds_recovered_080"] >= 8
    )
    print(
        f"  [Cap 4 Summary] Integrated_STP_AdEx: pre={u4['pre_shift_acc']['mean']:.4f} "
        f"ss={u4['steady_state_post_shift_acc']['mean']:.4f} margin={cap4_margin:.4f} "
        f"rec={u4['recovery_time_ms']['mean']:.1f}ms ({u4['seeds_recovered_080']}/10) -> PASS={cap4_passed}",
        flush=True,
    )

    # --- Cap 5 ---
    cap5_conds = ["Integrated_Core_A5", "Ablation_STP_Only", "Ablation_Fixed"]
    print(f"[Phase 2 Cap 5] Running {len(cap5_conds)} conditions x 3 gaps x 10 seeds (workers={args.workers})...", flush=True)
    cap5_raw: Dict[str, Dict[str, Any]] = {c: {} for c in cap5_conds}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for seed, rec in ex.map(_cap5_worker, SEEDS_10):
            for c in cap5_conds:
                cap5_raw[c][str(seed)] = rec[c]
            u5 = rec["Integrated_Core_A5"]["by_gap_ms"]
            print(f"  [Cap 5] seed {seed}: 25ms={u5['25']['test_acc']:.2f} 50ms={u5['50']['test_acc']:.2f} 100ms={u5['100']['test_acc']:.2f}", flush=True)

    cap5_summary: Dict[str, Any] = {}
    for c in cap5_conds:
        gap_sum = {}
        rel_075 = {}
        for g in ("25", "50", "100"):
            vals = [cap5_raw[c][str(s)]["by_gap_ms"][g]["test_acc"] for s in SEEDS_10]
            gap_sum[g] = summarize(vals)
            rel_075[g] = int(sum(1 for v in vals if v >= 0.75))
        cap5_summary[c] = {
            "accounting": cap5_raw[c]["101"]["by_gap_ms"]["50"]["accounting"],
            "acc_25ms": gap_sum["25"],
            "acc_50ms": gap_sum["50"],
            "acc_100ms": gap_sum["100"],
            "seeds_ge_075": rel_075,
            "per_seed": {
                str(s): {
                    "by_gap_ms": {
                        g: {k: v for k, v in cap5_raw[c][str(s)]["by_gap_ms"][g].items() if k != "accounting"}
                        for g in ("25", "50", "100")
                    }
                }
                for s in SEEDS_10
            },
        }
    u5_sum = cap5_summary["Integrated_Core_A5"]
    cap5_passed = bool(u5_sum["acc_50ms"]["mean"] >= 0.85 and u5_sum["acc_100ms"]["mean"] >= 0.75)
    print(
        f"  [Cap 5 Summary] Integrated_Core_A5: 25ms={u5_sum['acc_25ms']['mean']:.4f} "
        f"50ms={u5_sum['acc_50ms']['mean']:.4f} 100ms={u5_sum['acc_100ms']['mean']:.4f} -> PASS={cap5_passed}",
        flush=True,
    )

    all_passed = bool(cap3_passed and cap4_passed and cap5_passed)
    total_wall = time.perf_counter() - t0_all

    out = {
        "phase": "v0.8.0_phase2_integrated_core_regressions",
        "precision_mode": "cpu_float64",
        "protocol_file": "docs/validation/V0_7_2_VALIDATION_PROTOCOL.md",
        "protocol_sha256": hashlib.sha256((REPO_ROOT / "docs" / "validation" / "V0_7_2_VALIDATION_PROTOCOL.md").read_bytes()).hexdigest(),
        "design_file": "docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md",
        "design_sha256": hashlib.sha256((REPO_ROOT / "docs" / "architecture" / "V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md").read_bytes()).hexdigest(),
        "seeds": SEEDS_10,
        "v072_baselines": V072_BASELINES,
        "serialized_configs": {
            "cap3_integrated": IntegratedNetworkConfig.for_cap3(seed=101).to_dict(),
            "cap3_integrated_op4ab": IntegratedNetworkConfig.for_cap3(seed=101, op4a_enabled=True, op4b_enabled=True).to_dict(),
            "cap4_integrated": IntegratedNetworkConfig.for_cap4(seed=101).to_dict(),
            "cap5_integrated": IntegratedNetworkConfig.for_cap5(seed=101).to_dict(),
        },
        "cap3": {
            "gate": "Fresh ID >= 0.85, Fresh OOD >= 0.80, >= 8/10 seeds > 0.75 on both",
            "passed": cap3_passed,
            "conditions": cap3_summary,
        },
        "cap4": {
            "gate": "pre-shift >= 0.85, steady-state >= 0.80, >= +0.15 over fixed ablation, >= 8/10 seeds recover",
            "passed": cap4_passed,
            "steady_state_margin_vs_fixed": cap4_margin,
            "conditions": cap4_summary,
        },
        "cap5": {
            "gate": "Mean accuracy >= 0.85 at 50 ms AND >= 0.75 at 100 ms",
            "passed": cap5_passed,
            "conditions": cap5_summary,
        },
        "phase2_gate_passed": all_passed,
        "total_wall_s": total_wall,
    }

    out_path = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE2_REGRESSIONS.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE {out_path} in {total_wall:.1f}s | PHASE2_GATE_PASSED={all_passed}", flush=True)


if __name__ == "__main__":
    main()
