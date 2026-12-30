"""Phase 5C Work Package C (GPU-Batched): Retrospective 10-Seed WC Estimate on P2 (801-805 + 811-815).

Explicitly labeled RETROSPECTIVE DEVELOPMENT EXTENSION (NOT independent validation/confirmation).
Preserves exact config IDs, paired comparisons, and locks confirmation seeds 901-910.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Any, Dict, List

import numpy as np

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs

OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPC_RETRO10.json")
SEEDS_EARLY = [801, 802, 803, 804, 805]
SEEDS_LATE = [811, 812, 813, 814, 815]
ALL_SEEDS = SEEDS_EARLY + SEEDS_LATE


def _run_p2_seeds(cfg: Phase5Config, seeds: List[int]) -> Dict[str, Any]:
    sbs = [SeedBundle.from_sweep_seed(s) for s in seeds]
    datasets = [generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb) for sb in sbs]
    n_s = len(sbs)
    init_seeds: List[int] = []
    tr_a, tr_b, te_a, te_b, te_unk, te_tr, is_ab = [], [], [], [], [], [], []
    for role in ("ab", "sc"):
        for bi in range(n_s):
            init_seeds.append(sbs[bi].model_init_seed)
            tr_a.append(datasets[bi]["train_a"])
            tr_b.append(datasets[bi]["train_b"])
            te_a.append(datasets[bi]["test_a"])
            te_b.append(datasets[bi]["test_b"])
            te_unk.append(datasets[bi]["unknown_trials"])
            te_tr.append(datasets[bi]["transition_trials"])
            is_ab.append(role == "ab")

    bnet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    acc_meta = Phase5TransferNetwork(dataclasses.replace(cfg, precision_mode="cpu_float64"), sbs[0].model_init_seed).accounting().to_dict()
    for ti in range(len(tr_a[0])):
        bnet.run_trial_batch([tr_a[m][ti] for m in range(2 * n_s)], learn=is_ab)
    a0 = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a, use_oracle_context=True)], dtype=np.float64)[:n_s]
    w_a = bnet.w_slow[:n_s].copy() if bnet.w_slow is not None else bnet.w[:n_s].detach().cpu().numpy().copy()
    r_a = bnet.routing_distribution()[:n_s].copy()
    bnet.consolidate_routing()
    bnet.consolidate_weights()

    eval_pts = [20, 40, 60]
    curves = []
    for ti in range(len(tr_b[0])):
        bnet.run_trial_batch([tr_b[m][ti] for m in range(2 * n_s)], learn=True)
        if (ti + 1) in eval_pts:
            curves.append(np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_b, use_oracle_context=True)], dtype=np.float64))
    c_arr = np.stack(curves, axis=0)
    aaf_ora = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a, use_oracle_context=True)], dtype=np.float64)[:n_s]
    bab_ora = c_arr[-1, :n_s]
    bsc_ora = c_arr[-1, n_s:]
    da = c_arr[:, :n_s].mean(axis=0) - c_arr[:, n_s:].mean(axis=0)

    # Inferred context on AB members
    bnet.context_state[:] = 1.0 / bnet.num_contexts
    res_a_inf = bnet.evaluate_trials_batch(te_a, use_oracle_context=False)[:n_s]
    bnet.context_state[:] = 1.0 / bnet.num_contexts
    res_b_inf = bnet.evaluate_trials_batch(te_b, use_oracle_context=False)[:n_s]
    bnet.context_state[:] = 1.0 / bnet.num_contexts
    res_unk = bnet.evaluate_trials_batch(te_unk, use_oracle_context=False)[:n_s]
    bnet.context_state[:] = 1.0 / bnet.num_contexts
    res_tr = bnet.evaluate_trials_batch(te_tr, use_oracle_context=False)[:n_s]

    a_inf = np.array([r["acc"] for r in res_a_inf], dtype=np.float64)
    b_inf = np.array([r["acc"] for r in res_b_inf], dtype=np.float64)
    w_b = bnet.w_slow[:n_s].copy() if bnet.w_slow is not None else bnet.w[:n_s].detach().cpu().numpy().copy()
    r_b = bnet.routing_distribution()[:n_s].copy()

    per_seed = {}
    for bi, s in enumerate(seeds):
        j = 0.5 * (aaf_ora[bi] + bab_ora[bi])
        fg = a0[bi] - aaf_ora[bi]
        per_seed[str(s)] = {
            "acc_a_before": round(float(a0[bi]), 4),
            "acc_a_after": round(float(aaf_ora[bi]), 4),
            "acc_b_ab": round(float(bab_ora[bi]), 4),
            "acc_b_scratch": round(float(bsc_ora[bi]), 4),
            "joint": round(float(j), 4),
            "forgetting": round(float(fg), 4),
            "delta_aulc": round(float(da[bi]), 4),
            "inferred_a": round(float(a_inf[bi]), 4),
            "inferred_b": round(float(b_inf[bi]), 4),
            "gap_a": round(float(aaf_ora[bi] - a_inf[bi]), 4),
            "gap_b": round(float(bab_ora[bi] - b_inf[bi]), 4),
            "ctx_id_acc_a": round(float(res_a_inf[bi]["context_id_acc"]), 4),
            "ctx_id_acc_b": round(float(res_b_inf[bi]["context_id_acc"]), 4),
            "acc_unknown": round(float(res_unk[bi]["acc"]), 4),
            "acc_transition": round(float(res_tr[bi]["acc"]), 4),
            "weight_drift_l2": round(float(np.linalg.norm(w_b[bi] - w_a[bi])), 5),
            "route_drift_l2": round(float(np.linalg.norm(r_b[bi] - r_a[bi])), 5),
        }
    return {"accounting": acc_meta, "per_seed": per_seed}


def _summarize(per_seed: Dict[str, Dict[str, float]], seed_list: List[int]) -> Dict[str, Any]:
    rows = [per_seed[str(s)] for s in seed_list if str(s) in per_seed]
    if not rows:
        return {}
    keys = [
        "acc_a_before", "acc_a_after", "acc_b_ab", "acc_b_scratch", "joint", "forgetting",
        "delta_aulc", "inferred_a", "inferred_b", "gap_a", "gap_b",
        "ctx_id_acc_a", "ctx_id_acc_b", "acc_unknown", "acc_transition",
        "weight_drift_l2", "route_drift_l2",
    ]
    out: Dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = round(float(vals.mean()), 4)
        out[f"{k}_sd"] = round(float(vals.std(ddof=1) if len(vals) > 1 else 0.0), 4)
    out["pos_seeds_delta_aulc"] = int(sum(1 for r in rows if r["delta_aulc"] > 0.0))
    return out


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_phase5c2_configs("cuda_float64")
    # Also include WP-B minimal corrected context variants (pair_focused + T=0.05 + entropy gate)
    cfgs["G_WC_CtxFastSlow_PairT005"] = dataclasses.replace(
        cfgs["G_WC_CtxFastSlow"],
        name="G_WC_CtxFastSlow_PairT005",
        context_signature_mode="pair_focused",
        context_infer_temp=0.05,
        context_entropy_gate=False,
    )
    cfgs["H_WC_CtxFastSlow_PairT005"] = dataclasses.replace(
        cfgs["H_WC_CtxFastSlow"],
        name="H_WC_CtxFastSlow_PairT005",
        context_signature_mode="pair_focused",
        context_infer_temp=0.05,
        context_entropy_gate=False,
    )

    models = [
        "A_U4_Ref",
        "G_U6_DCaAP_STCConsolidated",
        "H_U6_DCaAP_CtxGated_STCConsolidated",
        "G_WC_FastSlow",
        "G_WC_CtxFastSlow",
        "H_WC_CtxFastSlow",
        "G_WC_CtxFastSlow_PairT005",
        "H_WC_CtxFastSlow_PairT005",
    ]
    out: Dict[str, Any] = {
        "pair": "P2_Cap7_PartialConflict_Reuse",
        "label": "RETROSPECTIVE_DEVELOPMENT_EXTENSION_NOT_INDEPENDENT_VALIDATION",
        "seeds_early": SEEDS_EARLY,
        "seeds_late": SEEDS_LATE,
        "confirmation_seeds_locked": "901-910",
        "models": {},
    }
    if OUT_PATH.exists():
        out = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    for m in models:
        out["models"].setdefault(m, {"accounting": {}, "per_seed": {}, "summary_801_805": {}, "summary_811_815": {}, "summary_pooled_10": {}})
        missing = [s for s in ALL_SEEDS if str(s) not in out["models"][m]["per_seed"]]
        if missing:
            ts = time.perf_counter()
            res = _run_p2_seeds(cfgs[m], missing)
            out["models"][m]["accounting"] = res["accounting"]
            out["models"][m]["per_seed"].update(res["per_seed"])
            out["models"][m]["summary_801_805"] = _summarize(out["models"][m]["per_seed"], SEEDS_EARLY)
            out["models"][m]["summary_811_815"] = _summarize(out["models"][m]["per_seed"], SEEDS_LATE)
            out["models"][m]["summary_pooled_10"] = _summarize(out["models"][m]["per_seed"], ALL_SEEDS)
            s10 = out["models"][m]["summary_pooled_10"]
            print(
                f"[WP-C] {m:36s} ({len(missing):2d} seeds, {time.perf_counter()-ts:5.1f}s) | "
                f"10-seed: A0={s10['acc_a_before']:.3f} Aaf={s10['acc_a_after']:.3f} Bab={s10['acc_b_ab']:.3f} "
                f"J={s10['joint']:.3f} Fgt={s10['forgetting']:+.3f} dAULC={s10['delta_aulc']:+.3f} ({s10['pos_seeds_delta_aulc']}/10) | "
                f"InfGap(dA={s10['gap_a']:+.3f},dB={s10['gap_b']:+.3f})",
                flush=True,
            )
            OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"DONE WP-C in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

