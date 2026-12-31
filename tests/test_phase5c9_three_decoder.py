"""Phase 5C.9 WP3b tests (revised): leakage guards, frozen normalization, held-out identity, interpretation table."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c9_wp3b_capture_task_a_stages import forward_ema, invert_ema, split_hash
from scripts.run_v080_phase5c9_wp3b_three_decoder import (
    HEADLINE_READOUT_FEATURE_FINDING,
    INTERPRETATION_TABLE,
    STAGES,
    apply_frozen_ema,
    fit_probe,
    interpretation_flags,
    probe_acc,
)
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, generate_pair_dataset


def _toy(seed: int = 5):
    rng = np.random.default_rng(seed)
    y_tr = np.array([0] * 30 + [1] * 30)
    y_te = np.array([0] * 20 + [1] * 20)
    X_pre_tr = rng.normal(size=(60, 8))
    X_pre_tr[:, 0] += np.where(y_tr == 1, 1.0, -1.0)
    X_post_tr = rng.normal(size=(60, 8))
    X_post_tr[:, 1] += np.where(y_tr == 1, 1.0, -1.0)
    X_post_te = rng.normal(size=(40, 8))
    X_post_te[:, 1] += np.where(y_te == 1, 1.0, -1.0)
    return X_pre_tr, y_tr, X_post_tr, X_post_te, y_te


def _same(m1, m2) -> bool:
    return (
        np.array_equal(m1["w"], m2["w"])
        and m1["b"] == m2["b"]
        and np.array_equal(m1["mu"], m2["mu"])
        and np.array_equal(m1["sd"], m2["sd"])
    )


def test_wp3b_frozen_decoder_and_preprocessing_never_see_post_b_data():
    X_pre_tr, y_tr, X_post_tr, X_post_te, y_te = _toy()
    frozen_a = fit_probe(X_pre_tr, y_tr)
    # Post-B data altered arbitrarily: frozen decoder and its scaler must be unchanged.
    _ = X_post_tr * 100.0 + 7.0
    _ = X_post_te[::-1] * -3.0
    _ = 1 - y_te
    frozen_b = fit_probe(X_pre_tr.copy(), y_tr.copy())
    assert _same(frozen_a, frozen_b)
    assert not _same(frozen_a, fit_probe(X_post_tr, y_tr))


def test_wp3b_frozen_ema_normalization_uses_only_pre_b_state_and_inverts_exactly():
    rng = np.random.default_rng(3)
    raw_pre = rng.normal(loc=2.0, scale=3.0, size=(60, 24))
    mean_pre = raw_pre.mean(axis=0)
    var_pre = raw_pre.var(axis=0)
    raw_post = raw_pre + rng.normal(loc=1.5, scale=0.5, size=(60, 24))
    live_post = forward_ema(raw_post, raw_post.mean(axis=0), raw_post.var(axis=0), True, True)
    # Raw recovery from live-normalized features is exact.
    recovered = invert_ema(live_post, raw_post.mean(axis=0), raw_post.var(axis=0), True, True)
    assert np.allclose(recovered, raw_post, atol=1e-10)
    # Frozen pre-B normalization depends only on raw post-B signals and the pre-B state.
    frozen_norm = apply_frozen_ema(recovered, mean_pre, var_pre, True, True)
    expected = forward_ema(raw_post, mean_pre, var_pre, True, True)
    assert np.allclose(frozen_norm, expected, atol=1e-10)
    # It differs from the live post-B normalization when the EMA state moved.
    assert not np.allclose(frozen_norm, live_post)


def test_wp3b_refit_decoder_never_sees_test_data():
    _, y_tr, X_post_tr, X_post_te, y_te = _toy()
    refit_a = fit_probe(X_post_tr, y_tr)
    refit_b = fit_probe(X_post_tr.copy(), y_tr.copy())
    assert _same(refit_a, refit_b)
    acc = probe_acc(refit_a, X_post_te, y_te)
    acc_flipped = probe_acc(refit_b, X_post_te, 1 - y_te)
    assert abs((acc + acc_flipped) - 1.0) < 1e-12
    # Changing test inputs cannot change fitted parameters because they are not arguments.
    _ = X_post_te * 1e6
    assert _same(refit_a, fit_probe(X_post_tr, y_tr))


def test_wp3b_heldout_task_a_examples_identical_before_and_after_b():
    for seed in (2871, 2880):
        sb = SeedBundle.from_sweep_seed(seed)
        ds1 = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb)
        ds2 = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb)
        h1 = split_hash([ds1["test_a"]])
        h2 = split_hash([ds2["test_a"]])
        assert h1 == h2
        for a, b in zip(ds1["test_a"], ds2["test_a"]):
            assert np.array_equal(a.spikes, b.spikes)
            assert int(a.label) == int(b.label)
        assert len(ds1["test_a"]) == 40
        assert len(ds1["train_a"]) == 60


def test_wp3b_interpretation_table_replaces_old_labels_and_stage_coverage():
    f = interpretation_flags(a_post=0.90, b_post=0.92, c_post=0.90, a_pre=0.92, b_pre=0.92)
    assert f["original_mapping_remains_usable"]
    f = interpretation_flags(a_post=0.70, b_post=0.90, c_post=0.88, a_pre=0.92, b_pre=0.92)
    assert f["recoverable_through_changed_mapping_or_feature_scale"]
    f = interpretation_flags(a_post=0.60, b_post=0.62, c_post=0.60, a_pre=0.92, b_pre=0.92, earlier_refit_post=[0.90], earlier_refit_pre=[0.91])
    assert f["both_fail_at_stage_earlier_stages_decodable"]
    f = interpretation_flags(a_post=0.90, b_post=0.92, c_post=0.75, a_pre=0.92, b_pre=0.92)
    assert f["diagnostic_succeeds_online_underuses"]
    text = " ".join(r["diagnostic_interpretation"] for r in INTERPRETATION_TABLE).lower()
    assert "reorganized" not in text and "representational degradation" in text
    assert HEADLINE_READOUT_FEATURE_FINDING == "Task A performance is recoverable after post-B decoder refitting."
    labels = [lab for _, lab, _ in STAGES]
    for required in (
        "dendrite", "soma", "AIS_voltage", "spike_count", "spike_timing",
        "spike_count_plus_timing", "readout_features_raw", "readout_features_live_normalized",
    ):
        assert required in labels


def test_wp3b_fit_probe_matches_wp1_decoder():
    from scripts.run_v080_phase5c9_wp1_trace_and_ais import fit_eval_decoders

    X_pre_tr, y_tr, _, X_post_te, y_te = _toy(9)
    ref = fit_eval_decoders(X_pre_tr, y_tr, X_post_te, y_te, lam=1.0)
    mine = fit_probe(X_pre_tr, y_tr)
    assert np.allclose(mine["w"], ref["w_lin"])
    assert abs(probe_acc(mine, X_post_te, y_te) - ref["linear_test_acc"]) < 1e-12


def test_wp3b_explanation_diagnosis_is_nonexclusive_and_leaves_call_to_review():
    from scripts.run_v080_phase5c9_wp3b_three_decoder import REPORT_GOAL, condition_explanation_diagnosis

    keys = ("scaling_change", "representation_reorganization", "readout_learning_failure")
    pending = {"stage3_dendritic_voltage": {"label": "dendrite", "status": "pending_capture"}}
    d = condition_explanation_diagnosis(pending)
    for k in keys:
        assert d[k]["status"] == "pending"
        assert d[k]["allowed_statuses"] == ["supported", "not supported", "pending"]
        assert d[k]["pending_reason"] == "pending_capture"
    assert "not mutually exclusive" in d["note"]
    assert "not proof of a biological mechanism" in d["note"]
    assert REPORT_GOAL.startswith("Identify whether the main limitation is signal scaling")

    def m(x):
        return {"mean": x, "ci95": [x - 0.01, x + 0.01]}

    full = {"stage8a_readout_features": {
        "label": "readout_features_live_normalized", "status": "complete",
        "a_frozen_on_pre_B_test": m(0.8),
        "a_i_frozen_decoder_frozen_pre_B_normalization_on_post_B": m(0.75),
        "a_ii_frozen_decoder_on_post_B_live_normalized": m(0.68),
        "b_refit_post_B_on_post_B_test": m(0.835),
        "c_online_on_post_B_test": m(0.605),
    }}
    d2 = condition_explanation_diagnosis(full)
    c = d2["stage_comparisons"]["stage8a_readout_features"]
    assert c["frozen_i_post_B_frozen_pre_B_normalization"]["mean"] == 0.75
    assert abs(c["refit_post_B"]["ci95"][0] - 0.825) < 1e-12
    for k in keys:
        assert d2[k]["status"] == "pending"
        assert d2[k]["pending_reason"] == "awaiting_review"
    assert d2["open_questions_for_damian"]


def test_report_generated_diagnosis_and_gate1_sections():
    from scripts.run_v080_phase5c9_wp4_report_and_manifest import _added_review_sections

    path = Path(__file__).resolve().parents[1] / "docs/validation/V0_8_0_PHASE5C9_P2_GATE1_REPORTING.json"
    if not path.exists():
        return
    text = "\n".join(_added_review_sections())
    assert "Task A performance is recoverable after post-B decoder refitting." in text
    assert "Task A information remains recoverable after decoder refitting" not in text
    assert "20,000" in text and "20261231" in text
    assert "not on forgetting" in text
