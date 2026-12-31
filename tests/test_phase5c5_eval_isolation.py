"""Unit tests for Phase 5C.5 WP1 evaluation-state isolation.

Covers all five required invariants:
  1. Evaluation branch order cannot alter independent evaluation results.
  2. Oracle evaluation cannot contaminate inferred-context evaluation.
  3. Each independent branch starts from the exact same recorded post-training snapshot.
  4. Continuous-stream mode intentionally preserves context_state and records the full sequence.
  5. Repeating an identical continuous stream is deterministic (bitwise identical).

Dev seeds only (803, 821). Confirmation seeds 901-910 are never used.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.eval_isolation import (
    EvaluationBranchSpec,
    capture_network_snapshot,
    evaluate_continuous_stream,
    evaluate_historical_5c3_compat,
    evaluate_independent,
    evaluate_oracle,
)
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

PAIR = "P2_Cap7_PartialConflict_Reuse"


def _strip_timing(eval_list):
    return [{k: v for k, v in d.items() if k != "ms_per_trial"} for d in eval_list]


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


@pytest.fixture(scope="module")
def trained_b21_803_821():
    torch.set_num_threads(1)
    cfg = _b21_cfg()
    seeds = [803, 821]
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init = [sb.model_init_seed for sb in bundles]
    net = BatchedPhase5TransferNetwork(cfg, init)
    for i in range(len(ds[0]["train_a"])):
        net.run_trial_batch([d["train_a"][i] for d in ds], learn=True)
    net.consolidate_routing()
    net.consolidate_weights()
    for step in range(60):
        net.run_trial_batch([d["train_b"][step] for d in ds], learn=True)
    snap = capture_network_snapshot(net)
    return net, ds, snap


def test_independent_branch_order_and_snapshot_isolation(trained_b21_803_821) -> None:
    """Invariants 1, 2, 3: order-invariant, oracle-isolated, identical base snapshot."""
    net, ds, snap = trained_b21_803_821
    test_a = [d["test_a"] for d in ds]
    test_b = [d["test_b"] for d in ds]

    order_1 = [
        EvaluationBranchSpec("B_oracle", test_b, use_oracle_context=True),
        EvaluationBranchSpec("A_inferred", test_a, use_oracle_context=False),
        EvaluationBranchSpec("A_oracle", test_a, use_oracle_context=True),
        EvaluationBranchSpec("B_inferred", test_b, use_oracle_context=False),
    ]
    order_2 = list(reversed(order_1))

    out_1 = evaluate_independent(net, order_1, snapshot=snap)
    out_2 = evaluate_independent(net, order_2, snapshot=snap)

    # Every branch starts from the exact same recorded snapshot
    for out in (out_1, out_2):
        assert all(a["matches_base_snapshot"] for a in out["branch_audit"])
        assert len({a["pre_snapshot_sha256"] for a in out["branch_audit"]}) == 1
        assert out["branch_audit"][0]["pre_snapshot_sha256"] == snap.state_sha256

    # Branch order cannot alter any deterministic metric
    for name in ("A_inferred", "B_inferred", "A_oracle", "B_oracle"):
        assert _strip_timing(out_1["results"][name]) == _strip_timing(out_2["results"][name])

    # Oracle mode runs in its own isolated snapshot and leaves net untouched
    ora = evaluate_oracle(net, "B_oracle", test_b, snapshot=snap)
    assert _strip_timing(ora["result"]) == _strip_timing(out_1["results"]["B_oracle"])
    assert capture_network_snapshot(net).state_sha256 == snap.state_sha256

    # Historical 5C.3 compatibility reproduces seed 803 A_post under corrected 13.75 nS baseline (pre-fix 3.4375 nS at 8c83aac was 0.925) without mutating snap
    hist = evaluate_historical_5c3_compat(net, test_b, test_a, snapshot=snap)
    assert abs(hist["results"]["A_post_inferred"][0]["acc"] - 0.85) < 1e-12
    assert capture_network_snapshot(net).state_sha256 == snap.state_sha256


def test_continuous_stream_preserves_state_and_is_deterministic(trained_b21_803_821) -> None:
    """Invariants 4 & 5: continuous stream preserves context state, records sequence, repeats identically."""
    net, ds, snap = trained_b21_803_821
    test_a = [d["test_a"] for d in ds]
    test_b = [d["test_b"] for d in ds]

    seq = [
        EvaluationBranchSpec("B_inf_1", test_b, use_oracle_context=False),
        EvaluationBranchSpec("A_inf_1", test_a, use_oracle_context=False),
        EvaluationBranchSpec("B_inf_2", test_b, use_oracle_context=False),
    ]
    run_1 = evaluate_continuous_stream(net, seq, snapshot=snap, restore_after=True)
    run_2 = evaluate_continuous_stream(net, seq, snapshot=snap, restore_after=True)

    # Full sequence is recorded
    assert [s["name"] for s in run_1["declared_sequence"]] == ["B_inf_1", "A_inf_1", "B_inf_2"]
    assert len(run_1["sequence_log"]) == 3

    # State is intentionally preserved across steps: step i post == step i+1 pre
    assert run_1["sequence_log"][0]["post_context_state_sha256"] == run_1["sequence_log"][1]["pre_context_state_sha256"]
    assert run_1["sequence_log"][1]["post_context_state_sha256"] == run_1["sequence_log"][2]["pre_context_state_sha256"]
    # And context state actually transitions between B and A
    assert run_1["sequence_log"][0]["post_context_state_sha256"] != run_1["sequence_log"][1]["post_context_state_sha256"]

    # Deterministic replay (all non-timing metrics and context states bitwise identical)
    for name in ("B_inf_1", "A_inf_1", "B_inf_2"):
        assert _strip_timing(run_1["results"][name]) == _strip_timing(run_2["results"][name])
    assert run_1["sequence_log"] == run_2["sequence_log"]
    assert run_1["final_context_state_sha256"] == run_2["final_context_state_sha256"]


def test_scalar_and_batched_eval_isolation_parity() -> None:
    """Verify snapshot/restore and independent mode work identically on scalar and batched networks."""
    torch.set_num_threads(1)
    cfg = _b21_cfg()
    sb = SeedBundle.from_sweep_seed(821)
    ds = generate_pair_dataset(PAIR, sb)

    snet = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    for i in range(6):
        snet.run_trial(ds["train_a"][i], learn=True)
        bnet.run_trial_batch([ds["train_a"][i]], learn=True)
    snet.consolidate_routing()
    snet.consolidate_weights()
    bnet.consolidate_routing()
    bnet.consolidate_weights()
    for i in range(6):
        snet.run_trial(ds["train_b"][i], learn=True)
        bnet.run_trial_batch([ds["train_b"][i]], learn=True)

    s_out = evaluate_independent(
        snet,
        [
            EvaluationBranchSpec("A_inf", ds["test_a"], use_oracle_context=False),
            EvaluationBranchSpec("B_inf", ds["test_b"], use_oracle_context=False),
        ],
    )
    b_out = evaluate_independent(
        bnet,
        [
            EvaluationBranchSpec("A_inf", [ds["test_a"]], use_oracle_context=False),
            EvaluationBranchSpec("B_inf", [ds["test_b"]], use_oracle_context=False),
        ],
    )
    assert abs(s_out["results"]["A_inf"]["acc"] - b_out["results"]["A_inf"][0]["acc"]) < 1e-12
    assert abs(s_out["results"]["B_inf"]["acc"] - b_out["results"]["B_inf"][0]["acc"]) < 1e-12
