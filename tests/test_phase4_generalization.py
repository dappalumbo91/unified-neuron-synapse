"""Unit tests for v0.8.0 Phase 4 generalization ablations and GRU audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse.network.integrated_core import IntegratedLearningNetwork
from run_v080_phase4_generalization import (
    CANDIDATE_SPECS,
    _augment_training_trials,
    _build_cap6_config,
    _make_cap6_splits,
    _run_gru_audited,
    _run_trial_with_optional_rate_norm,
)


def test_phase4_training_augmentation_is_deterministic_and_leak_free():
    tr, _, _ = _make_cap6_splits(201)
    aug1 = _augment_training_trials(tr, seed=201)
    aug2 = _augment_training_trials(tr, seed=201)
    assert len(aug1) == 3 * len(tr)
    # First 80 trials are verbatim clean tr
    for (sp_orig, y_orig), (sp_a, y_a) in zip(tr, aug1[: len(tr)]):
        assert y_orig == y_a
        assert np.array_equal(sp_orig, sp_a)
    # Deterministic across calls
    for (sp1, y1), (sp2, y2) in zip(aug1, aug2):
        assert y1 == y2
        assert np.array_equal(sp1, sp2)
    # All augmented spikes stay within cue window (steps 1..49)
    for sp, _ in aug1[len(tr) :]:
        assert float(sp[50:, :].sum()) == 0.0


def test_phase4_rate_norm_restores_synapse_g_bar():
    cfg = _build_cap6_config(seed=201)
    net = IntegratedLearningNetwork(cfg, device="cpu")
    orig_g = [syn.cfg.g_bar_nS for syn in net.net.synapses]
    tr, _, _ = _make_cap6_splits(201)
    r_ref = float(np.mean([float(sp.sum()) for sp, _ in tr]))
    pred = _run_trial_with_optional_rate_norm(net, tr[0][0], target_y=tr[0][1], learn=True, r_ref=r_ref)
    assert pred in (0, 1)
    after_g = [syn.cfg.g_bar_nS for syn in net.net.synapses]
    assert after_g == orig_g


def test_phase4_candidate_accounting():
    for name, expected_params, expected_edges in [
        ("B0_Integrated_Core_A5", 8, 8),
        ("A_TimingTolerant", 8, 8),
        ("B_RedundantRep", 16, 16),
        ("C_RateNorm", 8, 8),
        ("D_TrainAugment", 8, 8),
    ]:
        spec = CANDIDATE_SPECS[name]
        cfg = _build_cap6_config(
            seed=201,
            tau_decay_ms=spec["tau_decay_ms"],
            g_bar_nS=spec["g_bar_nS"],
            num_dendrites=spec["num_dendrites"],
            dendrite_routing=spec["dendrite_routing"],
            delays_ms=spec["delays_ms"],
        )
        net = IntegratedLearningNetwork(cfg, device="cpu")
        acct = net.accounting().to_dict()
        assert acct["trainable_parameters"] == expected_params
        assert acct["directed_edges"] == expected_edges


def test_phase4_audited_gru_parameter_parity_and_learning():
    tr, te_id, ood_map = _make_cap6_splits(101)
    res = _run_gru_audited(tr, te_id, seed=101, hidden=6, extra_sets=ood_map, epochs=60, lr=0.01)
    assert res["trainable_params"] == 230
    assert res["total_params"] == 230
    assert res["test_acc"] >= 0.85
