
"""Phase 5C.2 Development Runner (Seeds 811-815 ONLY; 901-910 remain LOCKED).

Stages:
  --stage wp1_and_p3h_cal : WP1 weight-consolidation matrix on P2 + P3-H difficulty calibration (L1/L2/L3)
  --stage wp2_p3h_full    : Full WP2 comparison on selected P3-H level (--p3h_pair P3H_Dev_L2) + original P3 replication
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import time
from typing import Any, Dict, List

import numpy as np

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
    run_baseline_transfer_seed,
)
from unified_neuron_synapse.network.phase5_transfer_batched import (
    BatchedPhase5TransferNetwork,
    run_uan_transfer_batch,
)
from scripts.run_v080_phase5c_dev import build_phase5c_configs

DEV_SEEDS_5C2 = [811, 812, 813, 814, 815]
OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C2_DEV_RESULTS.json")
BASELINES = [
    "Baseline_Linear_TwoWindow_16p",
    "Baseline_MLP_TwoWindow",
    "Baseline_GRU_MeanPool_Audited",
]


def build_phase5c2_configs(precision: str = "cuda_float64") -> Dict[str, Phase5Config]:
    base = build_phase5c_configs(precision)
    a_ref = base["A_U4_Ref"]
    b_ref = base["B_U6_Ref"]
    g_ref = base["G_U6_DCaAP_STCConsolidated"]
    h_ref = base["H_U6_DCaAP_CtxGated_STCConsolidated"]

    return {
        "A_U4_Ref": a_ref,
        "B_U6_Ref": b_ref,
        "G_U6_DCaAP_STCConsolidated": g_ref,
        "H_U6_DCaAP_CtxGated_STCConsolidated": h_ref,
        # Weight-only control (no routing STC)
        "G_WeightOnly_CtxFS": dataclasses.replace(
            b_ref,
            name="G_WeightOnly_CtxFS",
            weight_consolidation_mode="stc_ctx_fast_slow",
            weight_cons_lambda=0.10,
            weight_cons_damp=0.80,
            weight_fast_split=0.60,
            weight_fast_decay=0.0,
            weight_fast_clip=0.50,
        ),
        # G + shared fast/slow STC weight consolidation
        "G_WC_FastSlow": dataclasses.replace(
            g_ref,
            name="G_WC_FastSlow",
            weight_consolidation_mode="stc_fast_slow",
            weight_cons_lambda=0.10,
            weight_cons_damp=0.75,
            weight_fast_split=0.50,
            weight_fast_decay=0.02,
            weight_fast_clip=0.40,
        ),
        # G + context-aware fast/slow STC weight consolidation
        "G_WC_CtxFastSlow": dataclasses.replace(
            g_ref,
            name="G_WC_CtxFastSlow",
            weight_consolidation_mode="stc_ctx_fast_slow",
            weight_cons_lambda=0.10,
            weight_cons_damp=0.80,
            weight_fast_split=0.60,
            weight_fast_decay=0.0,
            weight_fast_clip=0.50,
        ),
        # Rigidity-deadlock stress control (no fast weights, near-frozen slow weights)
        "G_WC_RigidTrap": dataclasses.replace(
            g_ref,
            name="G_WC_RigidTrap",
            weight_consolidation_mode="stc_fast_slow",
            weight_cons_lambda=0.50,
            weight_cons_damp=0.98,
            weight_fast_split=0.0,
            weight_fast_decay=0.0,
            weight_fast_clip=0.0,
        ),
        # H + shared fast/slow STC weight consolidation
        "H_WC_FastSlow": dataclasses.replace(
            h_ref,
            name="H_WC_FastSlow",
            weight_consolidation_mode="stc_fast_slow",
            weight_cons_lambda=0.10,
            weight_cons_damp=0.75,
            weight_fast_split=0.50,
            weight_fast_decay=0.02,
            weight_fast_clip=0.40,
        ),
        # H + context-aware fast/slow STC weight consolidation
        "H_WC_CtxFastSlow": dataclasses.replace(
            h_ref,
            name="H_WC_CtxFastSlow",
            weight_consolidation_mode="stc_ctx_fast_slow",
            weight_cons_lambda=0.10,
            weight_cons_damp=0.80,
            weight_fast_split=0.60,
            weight_fast_decay=0.0,
            weight_fast_clip=0.50,
        ),
    }


def _load_ckpt() -> Dict[str, Any]:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    return {
        "campaign": "v080_phase5c2_dev_seeds_811_815",
        "seeds": DEV_SEEDS_5C2,
        "records": {},
        "oracle_diagnostics": {},
    }


def _save_ckpt(data: Dict[str, Any]) -> None:
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_PATH)


def _run_oracle_w_restore(cfg: Phase5Config, pair_id: str, seeds: List[int]) -> Dict[str, Any]:
    sbs = [SeedBundle.from_sweep_seed(s) for s in seeds]
    dss = [generate_pair_dataset(pair_id, sb) for sb in sbs]  # type: ignore[arg-type]
    net = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed for sb in sbs])
    for t in range(len(dss[0]["train_a"])):
        net.run_trial_batch([ds["train_a"][t] for ds in dss], learn=True)
    net.consolidate_routing()
    a0 = [float(r["acc"]) for r in net.evaluate_trials_batch([ds["test_a"] for ds in dss])]
    snap_w = net.w.clone()
    for t in range(len(dss[0]["train_b"])):
        net.run_trial_batch([ds["train_b"][t] for ds in dss], learn=True)
    a1 = [float(r["acc"]) for r in net.evaluate_trials_batch([ds["test_a"] for ds in dss])]
    net.w.copy_(snap_w)
    a_restored = [float(r["acc"]) for r in net.evaluate_trials_batch([ds["test_a"] for ds in dss])]
    return {
        "note": "ORACLE diagnostic only -- NOT a learned consolidation mechanism",
        "pair": pair_id,
        "model": cfg.name,
        "seeds": seeds,
        "a_before_b_mean": float(np.mean(a0)),
        "a_after_b_mean": float(np.mean(a1)),
        "a_after_b_w_restored_mean": float(np.mean(a_restored)),
        "forgetting_unrestored": float(np.mean(a0) - np.mean(a1)),
        "per_seed_w_restored": a_restored,
    }


def _run_uan_group(data: Dict[str, Any], cfgs: Dict[str, Phase5Config], pair_id: str, model_names: List[str]) -> None:
    sbs = [SeedBundle.from_sweep_seed(s) for s in DEV_SEEDS_5C2]
    for mname in model_names:
        missing = [(pair_id, sb) for sb in sbs if f"{pair_id}::{mname}::s{sb.sweep_seed}" not in data["records"]]
        if not missing:
            continue
        t0 = time.perf_counter()
        recs = run_uan_transfer_batch(cfgs[mname], missing, ladder=True)
        for (_, sb), rec in zip(missing, recs):
            data["records"][f"{pair_id}::{mname}::s{sb.sweep_seed}"] = rec
        _save_ckpt(data)
        dt = time.perf_counter() - t0
        j = np.mean([data["records"][f"{pair_id}::{mname}::s{s}"].get("joint", 0.0) for s in DEV_SEEDS_5C2])
        fg = np.mean([data["records"][f"{pair_id}::{mname}::s{s}"]["forgetting"] for s in DEV_SEEDS_5C2])
        bab = np.mean([data["records"][f"{pair_id}::{mname}::s{s}"].get("acc_b_ab", data["records"][f"{pair_id}::{mname}::s{s}"].get("b_final_ab", 0.0)) for s in DEV_SEEDS_5C2])
        vl = np.mean([data["records"][f"{pair_id}::{mname}::s{s}"]["ladder"]["very_limited"]["delta_aulc"] for s in DEV_SEEDS_5C2])
        fl = np.mean([data["records"][f"{pair_id}::{mname}::s{s}"]["delta_aulc"] for s in DEV_SEEDS_5C2])
        print(f"[UAN] {pair_id}::{mname:34s} ({dt:5.1f}s) | J={j:.3f} Fgt={fg:+.3f} B_ab={bab:.3f} VL={vl:+.3f} Full={fl:+.3f}", flush=True)


def _run_baseline_group(data: Dict[str, Any], pair_id: str) -> None:
    for bname in BASELINES:
        ran = False
        t0 = time.perf_counter()
        for s in DEV_SEEDS_5C2:
            key = f"{pair_id}::{bname}::s{s}"
            if key in data["records"]:
                continue
            sb = SeedBundle.from_sweep_seed(s)
            data["records"][key] = run_baseline_transfer_seed(bname, pair_id, sb, ladder=True)  # type: ignore[arg-type]
            ran = True
        if ran:
            _save_ckpt(data)
            dt = time.perf_counter() - t0
            j = np.mean([data["records"][f"{pair_id}::{bname}::s{s}"].get("joint", 0.0) for s in DEV_SEEDS_5C2])
            fg = np.mean([data["records"][f"{pair_id}::{bname}::s{s}"]["forgetting"] for s in DEV_SEEDS_5C2])
            bsc = np.mean([data["records"][f"{pair_id}::{bname}::s{s}"].get("acc_b_scratch", data["records"][f"{pair_id}::{bname}::s{s}"].get("b_final_scratch", 0.0)) for s in DEV_SEEDS_5C2])
            fl = np.mean([data["records"][f"{pair_id}::{bname}::s{s}"]["delta_aulc"] for s in DEV_SEEDS_5C2])
            print(f"[BSL] {pair_id}::{bname:34s} ({dt:5.1f}s) | J={j:.3f} Fgt={fg:+.3f} B_sc={bsc:.3f} Full={fl:+.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["wp1_and_p3h_cal", "wp2_p3h_full"], required=True)
    ap.add_argument("--p3h_pair", default="P3H_Dev_L2")
    ap.add_argument("--precision", default="cuda_float64")
    args = ap.parse_args()

    cfgs = build_phase5c2_configs(args.precision)
    data = _load_ckpt()

    if args.stage == "wp1_and_p3h_cal":
        # WP1: All 10 UAN configs + 3 baselines on P2 (seeds 811-815)
        _run_uan_group(data, cfgs, "P2_Cap7_PartialConflict_Reuse", list(cfgs.keys()))
        _run_baseline_group(data, "P2_Cap7_PartialConflict_Reuse")
        if "P2_G_oracle_w_restore_811_815" not in data["oracle_diagnostics"]:
            data["oracle_diagnostics"]["P2_G_oracle_w_restore_811_815"] = _run_oracle_w_restore(
                cfgs["G_U6_DCaAP_STCConsolidated"], "P2_Cap7_PartialConflict_Reuse", DEV_SEEDS_5C2
            )
            _save_ckpt(data)
            print("[ORACLE]", data["oracle_diagnostics"]["P2_G_oracle_w_restore_811_815"], flush=True)
        # WP2a: P3-H difficulty calibration (L1, L2, L3) with U4, G, and 3 baselines
        for lvl in ["P3H_Dev_L1", "P3H_Dev_L2", "P3H_Dev_L3"]:
            _run_baseline_group(data, lvl)
            _run_uan_group(data, cfgs, lvl, ["A_U4_Ref", "G_U6_DCaAP_STCConsolidated"])
    elif args.stage == "wp2_p3h_full":
        # WP2b: Full comparison on selected P3-H level + original P3 replication
        models = [
            "A_U4_Ref", "B_U6_Ref", "G_U6_DCaAP_STCConsolidated", "H_U6_DCaAP_CtxGated_STCConsolidated",
            "G_WC_FastSlow", "G_WC_CtxFastSlow", "H_WC_FastSlow", "H_WC_CtxFastSlow",
        ]
        _run_uan_group(data, cfgs, args.p3h_pair, models)
        _run_baseline_group(data, args.p3h_pair)
        _run_uan_group(data, cfgs, "P3_TemporalSequence_OrderTransfer", [
            "A_U4_Ref", "G_U6_DCaAP_STCConsolidated", "H_U6_DCaAP_CtxGated_STCConsolidated",
            "G_WC_CtxFastSlow", "H_WC_CtxFastSlow",
        ])
        _run_baseline_group(data, "P3_TemporalSequence_OrderTransfer")

    print(f"DONE stage={args.stage}. Total records in {OUT_PATH}: {len(data['records'])}", flush=True)


if __name__ == "__main__":
    main()

