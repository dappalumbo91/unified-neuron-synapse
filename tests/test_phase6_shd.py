"""Unit tests for v0.8.0 Phase 6 (Stage 1) opt-in SHD speech proof-of-concept module.

Runs cleanly on CPU without h5py or external SHD data files.
"""
from __future__ import annotations

import numpy as np
import pytest

from unified_neuron_synapse.experimental.phase6_shd import (
    STAGE_NAMES,
    Phase6SHDConfig,
    Phase6SHDNetwork,
    bin_shd_spikes,
    build_param_matched_lstm,
    build_param_matched_transformer,
    downsample_binned_for_seq_baseline,
    evaluate_stage_tracing,
    evaluate_three_decoder_shift,
    fit_eval_linear_count_baseline,
    fit_eval_linear_timing_baseline,
    holm_bonferroni,
    make_speaker_val_split,
    make_synthetic_shd_smoke_dataset,
    train_eval_torch_baseline,
    validate_phase6_seed,
)
from unified_neuron_synapse.precision import PrecisionPolicyError


def test_seed_guard_blocks_locked_and_consumed() -> None:
    assert validate_phase6_seed(61001) == 61001
    for bad in (901, 910, 401, 505, 705, 825, 2875, 4110):
        with pytest.raises(ValueError):
            validate_phase6_seed(bad)


def test_precision_policy_blocks_float32_online_learning() -> None:
    cfg = Phase6SHDConfig(
        num_input_channels=20,
        raw_input_channels=20,
        num_classes=4,
        num_neurons=8,
        num_dendrites=2,
        fan_in_per_dendrite=8,
        duration_ms=40.0,
        dt_ms=2.0,
        precision_mode="float32_inference_only",
    )
    with pytest.raises(PrecisionPolicyError):
        Phase6SHDNetwork(cfg, seed=61001)


def test_binning_tonotopic_pooling_and_time_shuffle() -> None:
    tr, _ = make_synthetic_shd_smoke_dataset(seed=61001, n_train=4, n_test=2, num_classes=4, num_channels=70, duration_ms=100.0)
    s = tr[0]
    b_full, _ = bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)
    b_pool, _ = bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=14, raw_channels=70)
    b_shuf, _ = bin_shd_spikes(
        s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70, shuffle_times_rng=np.random.default_rng(123)
    )
    assert b_full.shape == (100, 70)
    assert b_pool.shape == (100, 14)
    assert b_full.sum() == b_pool.sum()
    # Time-shuffled control preserves exact per-channel spike counts
    np.testing.assert_allclose(b_full.sum(axis=0), b_shuf.sum(axis=0))


def test_speaker_val_split_disjoint() -> None:
    tr, _ = make_synthetic_shd_smoke_dataset(seed=61001, n_train=18, n_test=6, num_classes=3, num_channels=30, duration_ms=80.0)
    a, b = make_speaker_val_split(tr, val_speakers=(2,))
    assert len(a) > 0 and len(b) > 0
    assert set(x.speaker for x in a).isdisjoint(set(x.speaker for x in b))


@pytest.mark.parametrize("ais_mode", ["minimal_na", "adex"])
def test_phase6_uan_determinism_learning_and_stage_tracing(ais_mode: str) -> None:
    tr, te = make_synthetic_shd_smoke_dataset(
        seed=61001, n_train=24, n_test=12, num_classes=4, num_channels=40, duration_ms=60.0
    )
    cfg = Phase6SHDConfig(
        num_input_channels=40,
        raw_input_channels=40,
        num_classes=4,
        num_neurons=8,
        num_dendrites=2,
        fan_in_per_dendrite=10,
        duration_ms=60.0,
        dt_ms=2.0,
        ais_mode=ais_mode,  # type: ignore[arg-type]
        readout_windows=2,
        precision_mode="cpu_float64",
    )
    net1 = Phase6SHDNetwork(cfg, seed=61001)
    net2 = Phase6SHDNetwork(cfg, seed=61001)

    b0, _ = bin_shd_spikes(tr[0], duration_ms=60.0, dt_ms=2.0, num_channels=40, raw_channels=40)
    r1 = net1.run_trial(b0, label=tr[0].label, learn=True, capture_stages=True)
    r2 = net2.run_trial(b0, label=tr[0].label, learn=True, capture_stages=True)
    np.testing.assert_allclose(r1["logits"], r2["logits"], atol=0.0, rtol=0.0)
    assert set(r1["stages"].keys()) == set(STAGE_NAMES)

    # Accounting checks: synaptic + readout == stored
    acct = net1.accounting()
    assert acct.synaptic_trainable_params == 8 * 2 * 10
    assert acct.readout_trainable_params == (3 * 2 * 8) * 4 + 4
    assert acct.stored_trainable_params == acct.synaptic_trainable_params + acct.readout_trainable_params

    # Stage tracing + three-decoder shift smoke
    Xtr_b = [bin_shd_spikes(s, duration_ms=60.0, dt_ms=2.0, num_channels=40, raw_channels=40)[0] for s in tr]
    Xte_b = [bin_shd_spikes(s, duration_ms=60.0, dt_ms=2.0, num_channels=40, raw_channels=40)[0] for s in te]
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)

    for x, y in zip(Xtr_b, ytr):
        net1.run_trial(x, label=int(y), learn=True, capture_stages=False)

    tr_st = {k: [] for k in STAGE_NAMES}
    for x, y in zip(Xtr_b, ytr):
        rr = net1.run_trial(x, label=int(y), learn=False, capture_stages=True)
        for k in STAGE_NAMES:
            tr_st[k].append(rr["stages"][k])
    te_st = {k: [] for k in STAGE_NAMES}
    te_preds = []
    for x, y in zip(Xte_b, yte):
        rr = net1.run_trial(x, label=int(y), learn=False, capture_stages=True)
        te_preds.append(rr["pred"])
        for k in STAGE_NAMES:
            te_st[k].append(rr["stages"][k])

    tr_st_arr = {k: np.stack(v, axis=0) for k, v in tr_st.items()}
    te_st_arr = {k: np.stack(v, axis=0) for k, v in te_st.items()}
    onl_acc = float(np.mean(np.array(te_preds) == yte))
    trace = evaluate_stage_tracing(tr_st_arr, ytr, te_st_arr, yte, online_test_acc=onl_acc, num_classes=4)
    assert "stage9_online_output" in trace["stage_accuracy"]
    assert "rofeat_to_online_underuse_gap" in trace["bottlenecks"]

    td = evaluate_three_decoder_shift(
        tr_st_arr["stage8a_readout_features"],
        ytr,
        tr_st_arr["stage8a_readout_features"],
        ytr,
        te_st_arr["stage8a_readout_features"],
        yte,
        online_shift_eval_acc=onl_acc,
        num_classes=4,
    )
    assert 0.0 <= td["frozen_decoder_frozen_norm"] <= 1.0
    assert 0.0 <= td["refit_decoder"] <= 1.0


def test_baselines_and_parameter_matching() -> None:
    tr, te = make_synthetic_shd_smoke_dataset(
        seed=61002, n_train=24, n_test=12, num_classes=4, num_channels=40, duration_ms=60.0
    )
    Xtr = [bin_shd_spikes(s, duration_ms=60.0, dt_ms=2.0, num_channels=40, raw_channels=40)[0] for s in tr]
    Xte = [bin_shd_spikes(s, duration_ms=60.0, dt_ms=2.0, num_channels=40, raw_channels=40)[0] for s in te]
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)

    bl_c = fit_eval_linear_count_baseline(Xtr, ytr, Xte, yte, num_classes=4)
    bl_t = fit_eval_linear_timing_baseline(Xtr, ytr, Xte, yte, num_classes=4, num_time_bins=4, num_freq_bands=20)
    assert bl_c["readout_params"] == 40 * 4 + 4
    assert bl_t["readout_params"] == (4 * 20) * 4 + 4

    seq_tr = downsample_binned_for_seq_baseline(Xtr, seq_len=10, freq_dim=20)
    seq_te = downsample_binned_for_seq_baseline(Xte, seq_len=10, freq_dim=20)
    target_params = 4000

    lstm = build_param_matched_lstm(input_dim=20, num_classes=4, target_params=target_params, seed=61002)
    tf = build_param_matched_transformer(input_dim=20, num_classes=4, target_params=target_params, seed=61002)

    r_lstm = train_eval_torch_baseline(lstm, seq_tr, ytr, seq_te, yte, epochs=3, seed=61002)
    r_tf = train_eval_torch_baseline(tf, seq_tr, ytr, seq_te, yte, epochs=3, seed=61002)

    assert r_lstm["readout_params"] > 0
    assert r_tf["readout_params"] > 0
    assert abs(r_lstm["total_params"] - target_params) / target_params < 0.15
    assert abs(r_tf["total_params"] - target_params) / target_params < 0.25


def test_holm_bonferroni_monotonic_and_bounded() -> None:
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert pytest.approx(adj[0], abs=1e-9) == 0.04
    assert pytest.approx(adj[2], abs=1e-9) == 0.09
    assert pytest.approx(adj[1], abs=1e-9) == 0.09
    assert pytest.approx(adj[3], abs=1e-9) == 0.20

def test_phase6_refinement_opt_in_default_parity() -> None:
    cfg_default = Phase6SHDConfig(num_neurons=8, num_dendrites=2, fan_in_per_dendrite=8, duration_ms=40.0, dt_ms=1.0)
    assert cfg_default.ei_inhibition_enabled is False
    assert cfg_default.homeostatic_gain_enabled is False
    assert cfg_default.readout_divisive_norm is False

    cfg_explicit = Phase6SHDConfig(
        num_neurons=8, num_dendrites=2, fan_in_per_dendrite=8, duration_ms=40.0, dt_ms=1.0,
        ei_inhibition_enabled=False, homeostatic_gain_enabled=False, readout_divisive_norm=False,
    )
    net_a = Phase6SHDNetwork(cfg_default, seed=61091)
    net_b = Phase6SHDNetwork(cfg_explicit, seed=61091)
    x = (np.random.default_rng(61091).random((40, 700)) < 0.02).astype(np.float64)
    out_a = net_a.run_trial(x, label=0, learn=True)
    out_b = net_b.run_trial(x, label=0, learn=True)
    assert np.array_equal(out_a["logits"], out_b["logits"])
    assert out_a["total_spikes"] == out_b["total_spikes"]


def test_phase6_refinement_flags_run_and_preserve_param_count() -> None:
    base_cfg = Phase6SHDConfig(num_neurons=8, num_dendrites=2, fan_in_per_dendrite=8, duration_ms=40.0, dt_ms=1.0)
    base_acc = Phase6SHDNetwork(base_cfg, seed=61092).accounting()
    x = (np.random.default_rng(61092).random((40, 700)) < 0.02).astype(np.float64)
    for kw in [
        {"ei_inhibition_enabled": True},
        {"homeostatic_gain_enabled": True},
        {"readout_divisive_norm": True},
        {"ei_inhibition_enabled": True, "homeostatic_gain_enabled": True, "readout_divisive_norm": True},
    ]:
        cfg = Phase6SHDConfig(num_neurons=8, num_dendrites=2, fan_in_per_dendrite=8, duration_ms=40.0, dt_ms=1.0, **kw)
        net = Phase6SHDNetwork(cfg, seed=61092)
        acc = net.accounting()
        assert acc.readout_trainable_params == base_acc.readout_trainable_params
        assert acc.stored_trainable_params == base_acc.stored_trainable_params
        out = net.run_trial(x, label=1, learn=True, capture_stages=True)
        assert np.all(np.isfinite(out["logits"]))
