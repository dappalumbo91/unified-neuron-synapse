
"""Unit tests for Phase 5C.2: synaptic weight consolidation, P3-H generator, and selective routing stability."""

import numpy as np
import pytest

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    compute_routing_telemetry,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork


def _make_wc_cfg(mode: str, ctx_routing: bool = False) -> Phase5Config:
    return Phase5Config(
        name=f"test_{mode}",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        dendritic_mode="gidon_dcaap",
        temporal_feature_mode="two_window_dend",
        precision_mode="cpu_float64",
        lr_routing=0.10,
        routing_init_std=0.25,
        routing_grad_mode="combined",
        routing_context_gating=ctx_routing,
        routing_consolidation_mode="stc_tag_capture",
        routing_cons_lambda=0.08,
        routing_cons_damp=0.65,
        weight_consolidation_mode=mode,  # type: ignore[arg-type]
        weight_cons_lambda=0.08,
        weight_cons_damp=0.70,
        weight_fast_split=0.50,
        weight_fast_decay=0.02,
        weight_fast_clip=0.50,
    )


@pytest.mark.parametrize("mode,ctx_r", [("stc_fast_slow", False), ("stc_ctx_fast_slow", True)])
def test_weight_consolidation_scalar_batched_parity(mode: str, ctx_r: bool) -> None:
    cfg = _make_wc_cfg(mode, ctx_routing=ctx_r)
    sb = SeedBundle.from_sweep_seed(811)
    ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb, n_train_a=6, n_test_a=6, n_train_b=6, n_test_b=6)

    net_s = Phase5TransferNetwork(cfg, model_init_seed=sb.model_init_seed)
    net_b = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])

    for ex in ds["train_a"]:
        net_s.run_trial(ex, learn=True, use_oracle_context=True)
        net_b.run_trial_batch([ex], learn=True, use_oracle_context=True)

    net_s.consolidate_routing()
    net_s.consolidate_weights()
    net_b.consolidate_routing()
    net_b.consolidate_weights()

    assert np.max(np.abs(net_s.w_slow - net_b.w_slow[0])) < 1e-12
    assert np.max(np.abs(net_s.w_omega - net_b.w_omega[0])) < 1e-12

    for ex in ds["train_b"]:
        net_s.run_trial(ex, learn=True, use_oracle_context=True)
        net_b.run_trial_batch([ex], learn=True, use_oracle_context=True)

    assert np.max(np.abs(net_s.w_slow - net_b.w_slow[0])) < 1e-12
    if mode == "stc_ctx_fast_slow":
        assert np.max(np.abs(net_s.w_ctx - net_b.w_ctx[0])) < 1e-12
    else:
        assert np.max(np.abs(net_s.w_fast - net_b.w_fast[0])) < 1e-12

    # Verify both oracle and inferred evaluation match exactly
    for use_ora in (True, False):
        es = net_s.evaluate_trials(ds["test_a"], use_oracle_context=use_ora)
        eb = net_b.evaluate_trials_batch([ds["test_a"]], use_oracle_context=use_ora)[0]
        assert abs(es["acc"] - eb["acc"]) < 1e-12


def test_p3h_generator_determinism_balance_and_original_p3_unchanged() -> None:
    sb = SeedBundle.from_sweep_seed(811)
    p3_1 = generate_pair_dataset("P3_TemporalSequence_OrderTransfer", sb)
    p3_2 = generate_pair_dataset("P3_TemporalSequence_OrderTransfer", sb)
    assert np.array_equal(p3_1["train_a"][0].spikes, p3_2["train_a"][0].spikes)

    for pid in ("P3H_Dev_L1", "P3H_Dev_L2", "P3H_Dev_L3", "P3_Hard_TemporalOrder"):
        d1 = generate_pair_dataset(pid, sb)  # type: ignore[arg-type]
        d2 = generate_pair_dataset(pid, sb)  # type: ignore[arg-type]
        assert len(d1["train_a"]) == 60 and len(d1["train_b"]) == 60
        assert sum(ex.label for ex in d1["train_a"]) == 30
        assert sum(ex.label for ex in d1["train_b"]) == 30
        assert np.array_equal(d1["train_b"][0].spikes, d2["train_b"][0].spikes)


def test_selective_routing_stability_penalizes_frozen_routing() -> None:
    p0 = np.full((4, 4), 0.25)
    p_a = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7]])
    omega = np.ones((4, 4))
    # Frozen routing: Task A unchanged, Task B unchanged -> task_b_adaptation_l1 == 0
    m_frozen = compute_routing_telemetry(p0, p_a, p_a, route_a_before=p_a, route_a_after=p_a, route_b_after=p_a, omega=omega)
    assert m_frozen["task_b_adaptation_l1"] < 1e-12
    assert m_frozen["protected_cosine_a"] == pytest.approx(1.0)

    # Selectively stable routing: Task A barely moves, Task B adapts substantially
    p_a_after = p_a * 0.98 + 0.02 * p0
    p_b_after = np.roll(p_a, 1, axis=1)
    m_sel = compute_routing_telemetry(p0, p_a, p_a_after, route_a_before=p_a, route_a_after=p_a_after, route_b_after=p_b_after, omega=omega)
    assert m_sel["protected_cosine_a"] > 0.99
    assert m_sel["task_b_adaptation_l1"] > 0.20
    assert m_sel["selectivity_ratio"] > 20.0

