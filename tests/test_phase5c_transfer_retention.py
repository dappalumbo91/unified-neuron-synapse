"""Unit tests for Phase 5C opt-in Transfer-Retention Integration mechanisms."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    LADDER_BUDGETS,
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    compute_routing_telemetry,
    generate_pair_dataset,
    run_baseline_transfer_seed,
    run_uan_transfer_seed,
)
from unified_neuron_synapse.network.phase5_transfer_batched import (
    BatchedPhase5TransferNetwork,
    run_uan_transfer_batch,
)


def _c_cfg(name: str, **overrides) -> Phase5Config:
    base = dict(
        name=name,
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        precision_mode="cpu_float64",
        lr_readout=0.02,
        lr_routing=0.10,
        readout_center=True,
        readout_scale=True,
        dendritic_mode="linear",
        temporal_feature_mode="two_window_dend",
        routing_init_std=0.25,
        routing_grad_mode="combined",
    )
    base.update(overrides)
    return Phase5Config(**base)


def test_phase5c_accounting_separates_context_routing_and_consolidation_state() -> None:
    c_net = Phase5TransferNetwork(_c_cfg("C"), model_init_seed=801)
    d_net = Phase5TransferNetwork(_c_cfg("D", routing_context_gating=True), model_init_seed=801)
    e_net = Phase5TransferNetwork(_c_cfg("E", routing_consolidation_mode="stc_tag_capture"), model_init_seed=801)

    acc_c = c_net.accounting()
    acc_d = d_net.accounting()
    acc_e = e_net.accounting()

    assert acc_c.routing_trainable_params == 16
    assert acc_d.routing_trainable_params == 48  # 16 shared + 2*16 context-gated
    assert acc_d.functional_dof == acc_c.functional_dof + 24  # 2*4*(4-1)
    assert acc_e.routing_trainable_params == 16
    assert acc_e.extra_state_scalars == acc_c.extra_state_scalars + 32  # importance + anchor


def test_phase5c_context_gating_works_without_oracle_labels_and_matches_batched() -> None:
    cfg = _c_cfg("D_ctx", routing_context_gating=True, routing_ctx_split=0.5)
    seeds = SeedBundle.from_sweep_seed(801)
    ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", seeds, n_train_a=6, n_train_b=6, n_test_a=6, n_test_b=6)

    scalar = Phase5TransferNetwork(cfg, model_init_seed=seeds.model_init_seed)
    batched = BatchedPhase5TransferNetwork(cfg, model_init_seeds=[seeds.model_init_seed])

    for ex in ds["train_a"]:
        scalar.run_trial(ex, learn=True, use_oracle_context=True)
        batched.run_trial_batch([ex], learn=True, use_oracle_context=True)

    # Evaluate WITHOUT oracle context labels (inferred distributed context state only)
    ev_s = scalar.evaluate_trials(ds["test_a"], use_oracle_context=False)
    ev_b = batched.evaluate_trials_batch([ds["test_a"]], use_oracle_context=False)[0]
    assert abs(ev_s["acc"] - ev_b["acc"]) == 0.0
    assert abs(ev_s["context_id_acc"] - ev_b["context_id_acc"]) == 0.0
    assert float(np.max(np.abs(scalar.routing_logits - batched.routing_logits[0]))) < 1e-12
    assert float(np.max(np.abs(scalar.ctx_routing_logits - batched.ctx_routing_logits[0]))) < 1e-12
    # Verify context-specific routing actually moved during Task A
    assert float(np.max(np.abs(scalar.ctx_routing_logits[0]))) > 0.0


def test_phase5c_stc_consolidation_stabilizes_routing_and_matches_batched() -> None:
    cfg_free = _c_cfg("C_free")
    cfg_cons = _c_cfg("E_stc", routing_consolidation_mode="stc_tag_capture", routing_cons_lambda=0.12, routing_cons_damp=0.70)
    seeds = SeedBundle.from_sweep_seed(802)
    ds = generate_pair_dataset("P3_TemporalSequence_OrderTransfer", seeds, n_train_a=10, n_train_b=10, n_test_a=6, n_test_b=6)

    s_free = Phase5TransferNetwork(cfg_free, model_init_seed=seeds.model_init_seed)
    s_cons = Phase5TransferNetwork(cfg_cons, model_init_seed=seeds.model_init_seed)
    b_cons = BatchedPhase5TransferNetwork(cfg_cons, model_init_seeds=[seeds.model_init_seed])

    for ex in ds["train_a"]:
        s_free.run_trial(ex, learn=True, use_oracle_context=True)
        s_cons.run_trial(ex, learn=True, use_oracle_context=True)
        b_cons.run_trial_batch([ex], learn=True, use_oracle_context=True)

    r_a_free = s_free.routing_distribution().copy()
    r_a_cons = s_cons.routing_distribution().copy()
    s_cons.consolidate_routing()
    b_cons.consolidate_routing([0])
    assert s_cons.routing_consolidated is True
    assert float(np.max(np.abs(s_cons.routing_omega - b_cons.routing_omega[0]))) < 1e-12

    for ex in ds["train_b"]:
        s_free.run_trial(ex, learn=True, use_oracle_context=True)
        s_cons.run_trial(ex, learn=True, use_oracle_context=True)
        b_cons.run_trial_batch([ex], learn=True, use_oracle_context=True)

    assert float(np.max(np.abs(s_cons.routing_logits - b_cons.routing_logits[0]))) < 1e-12
    shift_free = float(np.mean(np.abs(s_free.routing_distribution() - r_a_free)))
    shift_cons = float(np.mean(np.abs(s_cons.routing_distribution() - r_a_cons)))
    assert shift_cons <= shift_free + 1e-12


def test_phase5c_ladder_and_routing_telemetry_contracts() -> None:
    seeds = SeedBundle.from_sweep_seed(801)
    # 1. Routing telemetry math checks
    p_init = np.full((4, 4), 0.25, dtype=np.float64)
    p_a = np.eye(4, dtype=np.float64) * 0.85 + 0.05
    p_a = p_a / p_a.sum(axis=1, keepdims=True)
    tel_same = compute_routing_telemetry(p_init, p_a, p_a)
    assert tel_same["cosine_stability_a_to_b"] == pytest.approx(1.0)
    assert tel_same["top1_preservation_a_to_b"] == pytest.approx(1.0)
    assert tel_same["l1_shift_a_to_b"] == pytest.approx(0.0)
    assert tel_same["effective_branches_after_a"] == pytest.approx(4.0, abs=1e-6)
    assert tel_same["active_branches_after_a"] == 4.0

    # 2. Baseline ladder check (exact match with full Phase 5 delta_aulc)
    b_rec = run_baseline_transfer_seed("Baseline_Linear_TwoWindow_16p", "P3_TemporalSequence_OrderTransfer", seeds, ladder=True)
    assert set(b_rec["ladder"].keys()) == set(LADDER_BUDGETS.keys())
    assert b_rec["ladder"]["full"]["delta_aulc"] == pytest.approx(b_rec["delta_aulc"])
