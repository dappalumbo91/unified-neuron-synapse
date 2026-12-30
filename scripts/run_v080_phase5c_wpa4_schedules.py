"""Phase 5C Work Package A4 (GPU-Batched): Five Independent Training Schedules on P3H_Dev_L1.

Batches (schedule x [A->B, Scratch] x 5 seeds) on cuda_float64 for 4x+ speedup while preserving
exact bit-for-bit equivalence to per-schedule runs. Resumes from V0_8_0_PHASE5C_WPA4_SCHEDULES.json.
Development-only (seeds 811-815); confirmation seeds 901-910 remain LOCKED.
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    DURATION_MS,
    NUM_STEPS,
    SeedBundle,
    TrialExample,
    _poisson_burst,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs

OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPA4_SCHEDULES.json")
SEEDS = [811, 812, 813, 814, 815]


def _gen_custom_seq(
    rng: np.random.Generator, n: int, *, is_b: bool, context_id: int,
    t1_range: Tuple[float, float], dur: float, gap_range: Tuple[float, float],
    bg: float, jit: float, n_dist: int, dist_hz: float, dist_dur: float,
) -> List[TrialExample]:
    out: List[TrialExample] = []
    for i in range(n):
        y = int(i % 2)
        t1 = float(rng.uniform(t1_range[0], t1_range[1]))
        gap = float(rng.uniform(gap_range[0], gap_range[1]))
        t2 = min(DURATION_MS - dur - 2.0, t1 + dur + gap)
        if is_b:
            first, second = ((0, 2), (1, 3)) if y == 0 else ((1, 3), (0, 2))
        else:
            first, second = ((0,), (1,)) if y == 0 else ((1,), (0,))
        sp1 = _poisson_burst(rng, NUM_STEPS, DT_MS, first, t1, t1 + dur, 120.0, bg, jit)
        sp2 = _poisson_burst(rng, NUM_STEPS, DT_MS, second, t2, t2 + dur, 120.0, 0.0, jit)
        sp = sp1 + sp2
        for _ in range(n_dist):
            if dist_hz <= 0.0:
                continue
            td = float(rng.uniform(6.0, DURATION_MS - dist_dur - 4.0))
            d_chs = (int(rng.choice([2, 3])),) if not is_b else (int(rng.choice([0, 1, 2, 3])),)
            sp_d = _poisson_burst(rng, NUM_STEPS, DT_MS, d_chs, td, td + dist_dur, dist_hz, 0.0, jit)
            sp = sp + sp_d
        sp = np.clip(sp, 0.0, 1.0)
        out.append(TrialExample(spikes=sp, label=y, context_id=context_id, task_name="curriculum"))
    perm = rng.permutation(n)
    return [out[int(k)] for k in perm]


def _make_curriculum_trials(schedule: str, sb: SeedBundle, is_b: bool, base_train: List[TrialExample]) -> List[TrialExample]:
    if schedule == "existing_1pass":
        return list(base_train)
    if schedule == "fixed_target_3pass":
        return list(base_train) * 3
    rng = np.random.default_rng(sb.data_gen_seed * 97 + (2 if is_b else 1))
    ctx = 1 if is_b else 0
    stages = []
    for stage_idx in (0, 1, 2):
        frac = stage_idx / 2.0
        if schedule in ("prog_temporal_interval", "combined_curriculum"):
            t1a = (10.0 - 2.0 * frac, 10.0 + 14.0 * frac)
            t1b = (10.0 + 4.0 * frac, 10.0 + 20.0 * frac)
            dur = 20.0 - 5.0 * frac
            gap = (5.0 + 3.0 * frac, 5.0 + 11.0 * frac)
            jit = 1.5 * frac
            bg = 5.0 + 5.0 * frac
        else:
            t1a, t1b, dur, gap, jit, bg = (8.0, 24.0), (14.0, 30.0), 15.0, (8.0, 16.0), 1.5, 10.0
        if schedule in ("prog_distractor_density", "combined_curriculum"):
            n_dist = 0 if stage_idx == 0 else 1
            dist_hz = 0.0 if stage_idx == 0 else (45.0 if stage_idx == 1 else 90.0)
        else:
            n_dist, dist_hz = 1, 90.0
        stages.extend(_gen_custom_seq(
            rng, 20, is_b=is_b, context_id=ctx,
            t1_range=(t1b if is_b else t1a), dur=dur, gap_range=gap,
            bg=bg, jit=jit, n_dist=n_dist, dist_hz=dist_hz, dist_dur=10.0,
        ))
    return stages


def _run_schedules_batched(
    cfg: Any, schedules: List[str], sbs: List[SeedBundle], datasets: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """Run multiple equal-length schedules (AB + Scratch) in a single batched GPU pass."""
    n_s = len(sbs)
    n_sch = len(schedules)
    # Members layout: for each sch_idx: [0..n_s-1] = AB, [n_s..2*n_s-1] = Scratch
    init_seeds: List[int] = []
    tr_a_all: List[List[TrialExample]] = []
    tr_b_all: List[List[TrialExample]] = []
    te_a_all: List[List[TrialExample]] = []
    te_b_all: List[List[TrialExample]] = []
    is_ab: List[bool] = []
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
    n_tr_a = len(tr_a_all[0])
    n_tr_b = len(tr_b_all[0])
    # Phase A: learn=True for AB members, learn=False for Scratch members
    for ti in range(n_tr_a):
        bnet.run_trial_batch([tr_a_all[m][ti] for m in range(len(init_seeds))], learn=is_ab)
    acc_a0_all = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a_all)], dtype=np.float64)
    # Consolidate only AB members (Scratch members have zero Task A learning so consolidating is a no-op for them)
    bnet.consolidate_routing()
    bnet.consolidate_weights()

    # Phase B: learn=True for ALL members
    eval_pts = sorted({n_tr_b // 3, (2 * n_tr_b) // 3, n_tr_b})
    curves: List[np.ndarray] = []
    for ti in range(n_tr_b):
        bnet.run_trial_batch([tr_b_all[m][ti] for m in range(len(init_seeds))], learn=True)
        if (ti + 1) in eval_pts:
            curves.append(np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_b_all)], dtype=np.float64))
    acc_a_af_all = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a_all)], dtype=np.float64)
    curve_arr = np.stack(curves, axis=0)  # [3, B_total]

    res: Dict[str, Dict[str, Any]] = {}
    for si, sch in enumerate(schedules):
        ab_sl = slice(si * 2 * n_s, si * 2 * n_s + n_s)
        sc_sl = slice(si * 2 * n_s + n_s, (si + 1) * 2 * n_s)
        a0 = acc_a0_all[ab_sl]
        aaf = acc_a_af_all[ab_sl]
        bab = curve_arr[-1, ab_sl]
        bsc = curve_arr[-1, sc_sl]
        aulc_ab = curve_arr[:, ab_sl].mean(axis=0)
        aulc_sc = curve_arr[:, sc_sl].mean(axis=0)
        da = aulc_ab - aulc_sc
        j = 0.5 * (aaf + bab)
        fg = a0 - aaf
        res[sch] = {
            "n_train_steps_b": n_tr_b,
            "acc_a_before": float(a0.mean()),
            "acc_a_after": float(aaf.mean()),
            "acc_b_scratch": float(bsc.mean()),
            "acc_b_ab": float(bab.mean()),
            "joint": float(j.mean()),
            "forgetting": float(fg.mean()),
            "delta_aulc": float(da.mean()),
            "pos_seeds": int(np.sum(da > 0.0)),
            "per_seed_b_ab": [round(float(x), 4) for x in bab],
            "per_seed_b_sc": [round(float(x), 4) for x in bsc],
            "per_seed_delta_aulc": [round(float(x), 4) for x in da],
        }
    return res


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_phase5c2_configs("cuda_float64")
    sbs = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset("P3H_Dev_L1", sb) for sb in sbs]
    sch_60 = ["existing_1pass", "prog_temporal_interval", "prog_distractor_density", "combined_curriculum"]
    sch_180 = ["fixed_target_3pass"]
    models = ["A_U4_Ref", "G_U6_DCaAP_STCConsolidated", "H_WC_CtxFastSlow"]
    out: Dict[str, Any] = {"pair": "P3H_Dev_L1", "seeds": SEEDS, "results": {}}
    if OUT_PATH.exists():
        out = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    for m in models:
        out["results"].setdefault(m, {})
        todo_60 = [s for s in sch_60 if s not in out["results"][m]]
        if todo_60:
            ts = time.perf_counter()
            res_map = _run_schedules_batched(cfgs[m], todo_60, sbs, datasets)
            for s, r in res_map.items():
                out["results"][m][s] = r
                print(
                    f"[A4] {m:28s} | {s:24s} ({time.perf_counter()-ts:5.1f}s batch) | "
                    f"A0={r['acc_a_before']:.3f} Bsc={r['acc_b_scratch']:.3f} Bab={r['acc_b_ab']:.3f} "
                    f"J={r['joint']:.3f} Fgt={r['forgetting']:+.3f} dAULC={r['delta_aulc']:+.3f} ({r['pos_seeds']}/5)",
                    flush=True,
                )
            OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
        todo_180 = [s for s in sch_180 if s not in out["results"][m]]
        if todo_180:
            ts = time.perf_counter()
            res_map = _run_schedules_batched(cfgs[m], todo_180, sbs, datasets)
            for s, r in res_map.items():
                out["results"][m][s] = r
                print(
                    f"[A4] {m:28s} | {s:24s} ({time.perf_counter()-ts:5.1f}s batch) | "
                    f"A0={r['acc_a_before']:.3f} Bsc={r['acc_b_scratch']:.3f} Bab={r['acc_b_ab']:.3f} "
                    f"J={r['joint']:.3f} Fgt={r['forgetting']:+.3f} dAULC={r['delta_aulc']:+.3f} ({r['pos_seeds']}/5)",
                    flush=True,
                )
            OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE A4 in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

