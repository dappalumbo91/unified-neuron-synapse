"""Unit and parity tests for Phase 5C.4 opt-in architectural development features."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork


def test_phase5c4_defaults_are_opt_in() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    for cfg in cfgs.values():
        assert cfg.weight_shared_knowledge_mode is False
        assert cfg.routing_freeze_first_n_trials == 0


def test_shared_knowledge_mode_zero_ctx_on_untagged_and_parity() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    cfg = dataclasses.replace(
        cfgs["H_WC_CtxFastSlow"],
        weight_tag_quantile_floor=0.5,
        weight_tag_sharpen_power=2.0,
        weight_shared_knowledge_mode=True,
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
    )
    sb = SeedBundle.from_sweep_seed(821)
    ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb)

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

    assert float(np.max(np.abs(snet.w_slow - bnet.w_slow[0]))) < 1e-12
    assert float(np.max(np.abs(snet.w_ctx - bnet.w_ctx[0]))) < 1e-12
    assert float(np.max(np.abs(snet.routing_logits - bnet.routing_logits[0]))) < 1e-12

    # Invariant: untagged synapses (omega == 0) must have strictly zero context residual
    untagged = snet.w_omega <= 1e-12
    assert int(np.sum(untagged)) > 0
    assert float(np.max(np.abs(snet.w_ctx[:, untagged]))) == 0.0


def test_staged_routing_schedule_freezes_early_and_resets_at_consolidation() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    cfg = dataclasses.replace(
        cfgs["G_U6_DCaAP_STCConsolidated"],
        routing_freeze_first_n_trials=3,
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
    )
    sb = SeedBundle.from_sweep_seed(822)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)

    snet = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    init_r = snet.routing_logits.copy()

    # First 3 trials: routing must stay frozen
    for i in range(3):
        snet.run_trial(ds["train_a"][i], learn=True)
        bnet.run_trial_batch([ds["train_a"][i]], learn=True)
    assert float(np.max(np.abs(snet.routing_logits - init_r))) == 0.0
    assert float(np.max(np.abs(bnet.routing_logits[0] - init_r))) == 0.0

    # Trial 4+: routing adapts and matches scalar-vs-batched
    for i in range(3, 6):
        snet.run_trial(ds["train_a"][i], learn=True)
        bnet.run_trial_batch([ds["train_a"][i]], learn=True)
    assert float(np.max(np.abs(snet.routing_logits - init_r))) > 1e-9
    assert float(np.max(np.abs(snet.routing_logits - bnet.routing_logits[0]))) < 1e-12

    # Consolidation resets the staged routing counter for Task B
    snet.consolidate_routing()
    bnet.consolidate_routing()
    post_cons_r = snet.routing_logits.copy()
    post_cons_r_b = bnet.routing_logits[0].copy()
    for i in range(3):
        snet.run_trial(ds["train_b"][i], learn=True)
        bnet.run_trial_batch([ds["train_b"][i]], learn=True)
    assert float(np.max(np.abs(snet.routing_logits - post_cons_r))) == 0.0
    assert float(np.max(np.abs(bnet.routing_logits[0] - post_cons_r_b))) == 0.0


def test_fixed_and_learned_routing_remain_distinct() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    c_fix = dataclasses.replace(cfgs["A_U4_Ref"], dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)
    c_lrn = dataclasses.replace(cfgs["G_U6_DCaAP_STCConsolidated"], dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)
    assert c_fix.routing_mode == "fixed_one_per_dendrite"
    assert c_lrn.routing_mode == "learned"
    sb = SeedBundle.from_sweep_seed(821)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)
    n_fix = BatchedPhase5TransferNetwork(c_fix, [sb.model_init_seed])
    n_lrn = BatchedPhase5TransferNetwork(c_lrn, [sb.model_init_seed])
    assert n_fix.accounting().directed_edges != n_lrn.accounting().directed_edges
    for i in range(5):
        n_fix.run_trial_batch([ds["train_a"][i]], learn=True)
        n_lrn.run_trial_batch([ds["train_a"][i]], learn=True)
    assert n_fix.routing_logits is None and n_lrn.routing_logits is not None

