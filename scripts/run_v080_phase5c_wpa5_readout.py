"""Phase 5C Work Package A5 (Mega-Batched GPU): Branch-Specific Temporal Readouts & Factor Attribution on P3H_Dev_L1.

Tests peak_only, time_to_peak, two_window_dend, two_window_plus_tpeak, four_window_dend across
A_U4_Ref, CTRL_U4_Linear_LearnedRoute, G_U6_DCaAP_STCConsolidated, and H_WC_CtxFastSlow,
plus conventional baselines under equivalent temporal features (incl. Baseline_Linear_FourWindow_32p).
Reuses exact A4 two_window_dend rows where identical and mega-batches equal-length schedules.
Development-only (seeds 811-815); confirmation seeds 901-910 remain LOCKED.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    _build_baseline_model,
    _extract_baseline_features,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from scripts.run_v080_phase5c_wpa4_schedules import _make_curriculum_trials

OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPA5_READOUT.json")
A4_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPA4_SCHEDULES.json")
SEEDS = [811, 812, 813, 814, 815]


def _run_schedules_batched(
    cfg: Phase5Config,
    schedules: List[str],
    sbs: List[SeedBundle],
    datasets: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    n_s = len(sbs)
    init_seeds: List[int] = []
    tr_a_all, tr_b_all, te_a_all, te_b_all, is_ab = [], [], [], [], []
    for sch in schedules:
        for role in ("ab", "sc"):
            for bi in range(n_s):
                init_seeds.append(sbs[bi].model_init_seed)
                tr_a_all.append(_make_curriculum_trials(sch, sbs[bi], False, datasets[bi]["train_a"]))
                tr_b_all.append(_make_curriculum_trials(sch, sbs[bi], True, datasets[bi]["train_b"]))
                te_a_all.append(datasets[bi]["test_a"])
                te_b_all.append(datasets[bi]["test_b"])
                is_ab.append(role == "ab")

    bnet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    acc_meta = Phase5TransferNetwork(
        dataclasses.replace(cfg, precision_mode="cpu_float64"), sbs[0].model_init_seed
    ).accounting().to_dict()
    n_tr_a = len(tr_a_all[0])
    n_tr_b = len(tr_b_all[0])
    for ti in range(n_tr_a):
        bnet.run_trial_batch([tr_a_all[m][ti] for m in range(len(init_seeds))], learn=is_ab)
    a0_all = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a_all)], dtype=np.float64)
    bnet.consolidate_routing()
    bnet.consolidate_weights()

    eval_pts = sorted({n_tr_b // 3, (2 * n_tr_b) // 3, n_tr_b})
    curves = []
    for ti in range(n_tr_b):
        bnet.run_trial_batch([tr_b_all[m][ti] for m in range(len(init_seeds))], learn=True)
        if (ti + 1) in eval_pts:
            curves.append(np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_b_all)], dtype=np.float64))
    aaf_all = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a_all)], dtype=np.float64)
    c_arr = np.stack(curves, axis=0)

    out_map: Dict[str, Dict[str, Any]] = {}
    for si, sch in enumerate(schedules):
        ab_sl = slice(si * 2 * n_s, si * 2 * n_s + n_s)
        sc_sl = slice(si * 2 * n_s + n_s, (si + 1) * 2 * n_s)
        a0 = a0_all[ab_sl]
        aaf = aaf_all[ab_sl]
        bab = c_arr[-1, ab_sl]
        bsc = c_arr[-1, sc_sl]
        da = c_arr[:, ab_sl].mean(axis=0) - c_arr[:, sc_sl].mean(axis=0)
        j = 0.5 * (aaf + bab)
        fg = a0 - aaf
        out_map[sch] = {
            "temporal_feature_mode": cfg.temporal_feature_mode,
            "schedule": sch,
            "accounting": acc_meta,
            "acc_a_before": float(a0.mean()),
            "acc_a_after": float(aaf.mean()),
            "acc_b_scratch": float(bsc.mean()),
            "acc_b_ab": float(bab.mean()),
            "joint": float(j.mean()),
            "forgetting": float(fg.mean()),
            "delta_aulc": float(da.mean()),
            "pos_seeds": int(np.sum(da > 0.0)),
            "per_seed_b_ab": [round(float(x), 4) for x in bab],
            "per_seed_joint": [round(float(x), 4) for x in j],
            "per_seed_delta_aulc": [round(float(x), 4) for x in da],
        }
    return out_map


def _run_baselines(sbs: List[SeedBundle], datasets: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for bname in [
        "Baseline_Linear_Count_8p",
        "Baseline_Linear_TwoWindow_16p",
        "Baseline_Linear_FourWindow_32p",
        "Baseline_MLP_TwoWindow",
        "Baseline_GRU_MeanPool_Audited",
    ]:
        lr = 0.08 if "GRU" in bname else 0.15
        a0s, aafs, babs, bscs, das = [], [], [], [], []
        stored = dof = 0
        for bi, sb in enumerate(sbs):
            ds = datasets[bi]
            m_ab, fmode, stored, dof = _build_baseline_model(bname, sb.model_init_seed)
            m_sc, _, _, _ = _build_baseline_model(bname, sb.model_init_seed)
            xa, ya = _extract_baseline_features(ds["train_a"], fmode)
            xb, yb = _extract_baseline_features(ds["train_b"], fmode)
            xta, yta = _extract_baseline_features(ds["test_a"], fmode)
            xtb, ytb = _extract_baseline_features(ds["test_b"], fmode)
            loss_fn = nn.CrossEntropyLoss()

            def eval_m(m, x, y):
                m.eval()
                with torch.no_grad():
                    return float((m(x).argmax(dim=-1) == y).float().mean().item())

            def train_m(m, x, y, epts=None, xe=None, ye=None):
                opt = torch.optim.SGD(m.parameters(), lr=lr)
                cv = []
                for i in range(x.shape[0]):
                    m.train(); opt.zero_grad(); loss_fn(m(x[i:i+1]), y[i:i+1]).backward(); opt.step()
                    if epts and (i + 1) in epts:
                        cv.append(eval_m(m, xe, ye))
                return cv

            epts = [20, 40, 60]
            train_m(m_ab, xa, ya)
            a0s.append(eval_m(m_ab, xta, yta))
            cab = train_m(m_ab, xb, yb, epts, xtb, ytb)
            aafs.append(eval_m(m_ab, xta, yta))
            csc = train_m(m_sc, xb, yb, epts, xtb, ytb)
            babs.append(cab[-1]); bscs.append(csc[-1]); das.append(float(np.mean(cab) - np.mean(csc)))
        j = 0.5 * (np.array(aafs) + np.array(babs))
        fg = np.array(a0s) - np.array(aafs)
        out[bname] = {
            "stored_trainable_params": stored,
            "functional_dof": dof,
            "acc_a_before": float(np.mean(a0s)),
            "acc_a_after": float(np.mean(aafs)),
            "acc_b_scratch": float(np.mean(bscs)),
            "acc_b_ab": float(np.mean(babs)),
            "joint": float(np.mean(j)),
            "forgetting": float(np.mean(fg)),
            "delta_aulc": float(np.mean(das)),
            "pos_seeds": int(np.sum(np.array(das) > 0.0)),
        }
        r = out[bname]
        print(f"[A5-BL] {bname:32s} ({stored:3d}p/{dof:3d}dof) | A0={r['acc_a_before']:.3f} Bab={r['acc_b_ab']:.3f} J={r['joint']:.3f} Fgt={r['forgetting']:+.3f} dAULC={r['delta_aulc']:+.3f} ({r['pos_seeds']}/5)", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_phase5c2_configs("cuda_float64")
    cfgs["CTRL_U4_Linear_LearnedRoute"] = dataclasses.replace(
        cfgs["A_U4_Ref"],
        name="CTRL_U4_Linear_LearnedRoute",
        routing_mode="learned_all_to_all",
        routing_grad_mode="combined",
    )
    sbs = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset("P3H_Dev_L1", sb) for sb in sbs]
    a4_data = json.loads(A4_PATH.read_text(encoding="utf-8"))["results"] if A4_PATH.exists() else {}

    out: Dict[str, Any] = {"pair": "P3H_Dev_L1", "seeds": SEEDS, "baselines": {}, "models": {}, "schedule_interactions": {}}
    if OUT_PATH.exists():
        out = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    if not out.get("baselines"):
        out["baselines"] = _run_baselines(sbs, datasets)
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Seed exact A4 two_window_dend rows (identical seeds, schedules, configs)
    for mname in ["A_U4_Ref", "G_U6_DCaAP_STCConsolidated", "H_WC_CtxFastSlow"]:
        out["models"].setdefault(mname, {})
        if "two_window_dend" not in out["models"][mname] and mname in a4_data and "existing_1pass" in a4_data[mname]:
            acc_meta = Phase5TransferNetwork(
                dataclasses.replace(cfgs[mname], precision_mode="cpu_float64"), sbs[0].model_init_seed
            ).accounting().to_dict()
            row = dict(a4_data[mname]["existing_1pass"])
            row["temporal_feature_mode"] = "two_window_dend"
            row["schedule"] = "existing_1pass"
            row["accounting"] = acc_meta
            out["models"][mname]["two_window_dend"] = row
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Mega-batched matrix:
    # 1. G and H_WC_CtxFastSlow: four_window_dend x [existing_1pass, prog_distractor_density, combined_curriculum] (1 batch each!)
    #    plus peak_only, time_to_peak, two_window_plus_tpeak (existing_1pass)
    # 2. A_U4_Ref: peak_only, four_window_dend (existing_1pass)
    # 3. CTRL_U4_Linear_LearnedRoute: two_window_dend, four_window_dend (existing_1pass)
    plan = [
        ("G_U6_DCaAP_STCConsolidated", "four_window_dend", ["existing_1pass", "prog_distractor_density", "combined_curriculum"]),
        ("H_WC_CtxFastSlow", "four_window_dend", ["existing_1pass", "prog_distractor_density", "combined_curriculum"]),
        ("G_U6_DCaAP_STCConsolidated", "two_window_plus_tpeak", ["existing_1pass"]),
        ("G_U6_DCaAP_STCConsolidated", "time_to_peak", ["existing_1pass"]),
        ("G_U6_DCaAP_STCConsolidated", "peak_only", ["existing_1pass"]),
        ("A_U4_Ref", "four_window_dend", ["existing_1pass"]),
        ("A_U4_Ref", "peak_only", ["existing_1pass"]),
        ("CTRL_U4_Linear_LearnedRoute", "two_window_dend", ["existing_1pass"]),
        ("CTRL_U4_Linear_LearnedRoute", "four_window_dend", ["existing_1pass"]),
    ]

    for mname, rmode, schs in plan:
        out["models"].setdefault(mname, {})
        todo = [
            s for s in schs
            if (s == "existing_1pass" and rmode not in out["models"][mname])
            or (s != "existing_1pass" and f"{mname}__{rmode}__{s}" not in out["schedule_interactions"])
        ]
        if not todo:
            continue
        ts = time.perf_counter()
        cfg = dataclasses.replace(cfgs[mname], name=f"{mname}__{rmode}", temporal_feature_mode=rmode)
        rmap = _run_schedules_batched(cfg, todo, sbs, datasets)
        elapsed = time.perf_counter() - ts
        for s, r in rmap.items():
            if s == "existing_1pass":
                out["models"][mname][rmode] = r
            else:
                out["schedule_interactions"][f"{mname}__{rmode}__{s}"] = r
            print(
                f"[A5] {mname:28s} | {rmode:21s} | {s:23s} ({elapsed:5.1f}s) | "
                f"p={r['accounting']['stored_trainable_params']:3d} A0={r['acc_a_before']:.3f} "
                f"Bsc={r['acc_b_scratch']:.3f} Bab={r['acc_b_ab']:.3f} J={r['joint']:.3f} "
                f"Fgt={r['forgetting']:+.3f} dAULC={r['delta_aulc']:+.3f} ({r['pos_seeds']}/5)",
                flush=True,
            )
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"DONE WP-A5 in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
