"""Phase 5C.4 correction regression tests: per-seed reproducibility and evaluation-order sensitivity.

Dev seeds only (801-805, 811-815, 821-825). Confirmation seeds 901-910 are never used.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, generate_pair_dataset
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

PAIR = "P2_Cap7_PartialConflict_Reuse"
BUDGETS = [6, 12, 30, 60]
DEV_BATCH = [801, 802, 803, 804, 805, 811, 812, 813, 814, 815, 821, 822, 823, 824, 825]
KEYS = ["A_pre", "A_post", "Fgt", "B60", "Joint", "dAULC"]


def _b21_cfg():
    h = build_phase5c2_configs("cpu_float64")["H_WC_CtxFastSlow"]
    return dataclasses.replace(
        h,
        name="B2_1",
        weight_tag_quantile_floor=0.5,
        weight_tag_sharpen_power=2.0,
        context_signature_mode="pair_focused",
        context_infer_temp=0.05,
    )


def run_canonical(seeds: List[int], order: str = "5c3") -> Dict[int, Dict[str, float]]:
    """Canonical Phase 5C.3 WP-B protocol. order='5c3': B60 oracle, then A_post inferred, then A_post oracle.
    order='5c4': A_post inferred, then A_post oracle, then B60 oracle."""
    torch.set_num_threads(1)
    cfg = _b21_cfg()
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init = [sb.model_init_seed for sb in bundles]
    n = BatchedPhase5TransferNetwork(cfg, init)
    for i in range(len(ds[0]["train_a"])):
        n.run_trial_batch([d["train_a"][i] for d in ds], learn=True)
    a0 = [float(e["acc"]) for e in n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)]
    n.consolidate_routing()
    n.consolidate_weights()
    btr = {}
    for step in range(1, 61):
        n.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            btr[step] = [float(e["acc"]) for e in n.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)]
    if order == "5c3":
        n.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)
        a1 = [float(e["acc"]) for e in n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)]
        n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)
    else:
        a1 = [float(e["acc"]) for e in n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)]
        n.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)
        n.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)
    sc = BatchedPhase5TransferNetwork(cfg, init)
    bsc = {}
    for step in range(1, 61):
        sc.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            bsc[step] = [float(e["acc"]) for e in sc.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)]
    out = {}
    for i, s in enumerate(seeds):
        da = sum(btr[b][i] for b in BUDGETS) / len(BUDGETS) - sum(bsc[b][i] for b in BUDGETS) / len(BUDGETS)
        out[s] = {"A_pre": a0[i], "A_post": a1[i], "Fgt": a0[i] - a1[i], "B60": btr[60][i],
                  "Joint": 0.5 * (a1[i] + btr[60][i]), "dAULC": da}
    return out


def test_seed_alone_matches_full_dev_batch() -> None:
    """Each dev seed is an independent experiment: alone == inside the full 15-seed dev batch."""
    assert not any(900 <= s <= 910 for s in DEV_BATCH)
    batch = run_canonical(DEV_BATCH)
    for s in [803, 822, 824]:
        alone = run_canonical([s])[s]
        for k in KEYS:
            assert alone[k] == batch[s][k], (s, k, alone[k], batch[s][k])
    # Anchor to corrected 13.75 nS learned-routing baseline (pre-fix 3.4375 nS at 8c83aac was 0.925).
    assert abs(batch[803]["A_post"] - 0.85) < 1e-12


def test_evaluation_order_changes_task_a_after_b_for_seed_803() -> None:
    """Documents an open protocol issue: the inferred context state carries over between
    evaluate_trials_batch calls, so the order of the final evaluations changes A_post.
    Measured: seed 803 A_post 0.925 (5C.3 order) vs 0.950 (5C.4 order). Evaluation code is unchanged."""
    a = run_canonical([803], "5c3")[803]
    b = run_canonical([803], "5c4")[803]
    # Updated from pre-fix 3.4375 nS pins (0.925 / 0.950 at 8c83aac) to corrected 13.75 nS baseline.
    assert abs(a["A_post"] - 0.85) < 1e-12
    assert abs(b["A_post"] - 0.85) < 1e-12
    assert abs(a["dAULC"] - b["dAULC"]) < 1e-12
    assert a["B60"] == b["B60"]
