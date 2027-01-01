"""Unit & verification tests for Phase 6 SHD v2 (audit-driven rebuild on core UnifiedNeuronV1)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from unified_neuron_synapse.experimental.phase6_shd import bin_shd_spikes, make_synthetic_shd_smoke_dataset
from unified_neuron_synapse.experimental.phase6_shd_v2 import (
    NumericalStabilityError,
    Phase6SHDV2Config,
    Phase6SHDV2Network,
    build_validated_neuron_config,
    train_eval_shd_v2,
)
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1


def test_step1_implicit_solver_stability_and_dt_convergence() -> None:
    """Verify zero OOB/NaN across full SHD conductance range (2..60 nS) and dt-halving convergence."""
    for ais_mode in ("adex", "minimal_na"):
        v_ends = []
        for dt_ms, n_sub in ((1.0, 20), (0.5, 10), (0.25, 5)):
            cfg = Phase6SHDV2Config(
                ais_mode=ais_mode,
                dt_ms=dt_ms,
                adex_substeps=max(4, int(round(8 * dt_ms))),
                minimal_na_substeps=n_sub,
            )
            ncfg, scfg = build_validated_neuron_config(cfg)
            n = UnifiedNeuronV1(config=ncfg, solver=scfg, batch_size=1)
            g = torch.zeros((1, ncfg.num_compartments), dtype=torch.float64)
            g[0, : ncfg.num_dendrites] = 60.0  # Previously blew up 100% of steps in old Forward Euler!
            steps = int(round(50.0 / dt_ms))
            for _ in range(steps):
                out = n.step(g_ampa_nS=g, dt_ms=dt_ms)
                assert torch.isfinite(out.v_mV).all()
                assert float(out.v_mV.min()) >= -120.0
                assert float(out.v_mV.max()) <= 80.0
            v_ends.append(float(n.v[0, -2]))  # soma end voltage
        # High-drive 60 nS: zero OOB/NaN and bounded end-voltage phase spread (< 2.0 mV)
        assert abs(v_ends[-1] - v_ends[0]) < 2.0, f"{ais_mode} high-drive dt convergence failed: {v_ends}"
        # Subthreshold 2 nS exact passive dt-halving convergence (< 0.1 mV)
        v_sub = []
        for dt_ms, n_sub in ((1.0, 20), (0.5, 10), (0.25, 5)):
            cfg = Phase6SHDV2Config(ais_mode=ais_mode, dt_ms=dt_ms, adex_substeps=8, minimal_na_substeps=n_sub)
            ncfg, scfg = build_validated_neuron_config(cfg)
            n = UnifiedNeuronV1(config=ncfg, solver=scfg, batch_size=1)
            g = torch.zeros((1, ncfg.num_compartments), dtype=torch.float64)
            g[0, : ncfg.num_dendrites] = 2.0
            for _ in range(int(round(50.0 / dt_ms))):
                n.step(g_ampa_nS=g, dt_ms=dt_ms)
            v_sub.append(float(n.v[0, -2]))
        assert abs(v_sub[-1] - v_sub[0]) < 0.1, f"{ais_mode} subthreshold dt convergence failed: {v_sub}"


def test_step1_batch_vs_single_trial_exact_parity() -> None:
    """Verify batched [B, N] CPU float64 execution matches B=1 single-trial execution to < 1e-12."""
    tr, _ = make_synthetic_shd_smoke_dataset(seed=62001, n_train=4, n_test=2, num_classes=4, num_channels=70, duration_ms=100.0)
    bins = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)

    cfg = Phase6SHDV2Config(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=16, num_dendrites=4, fan_in_per_dendrite=16,
        duration_ms=100.0, dt_ms=1.0, ais_mode="adex", recurrence_pv_enabled=True,
    )
    net_b = Phase6SHDV2Network(cfg, seed=62001)
    out_b = net_b.run_batch(bins, learn=False)

    net_1 = Phase6SHDV2Network(cfg, seed=62001)
    logits_1 = np.concatenate([net_1.run_batch(bins[i : i + 1], learn=False)["logits"] for i in range(4)], axis=0)
    assert np.max(np.abs(out_b["logits"] - logits_1)) < 1e-12


def test_step2_spike_only_readout_zero_spikes_collapses_logits() -> None:
    """Verify readout has zero subthreshold voltage leakage: zeroing spikes produces exact zero features."""
    tr, _ = make_synthetic_shd_smoke_dataset(seed=62002, n_train=4, n_test=2, num_classes=4, num_channels=70, duration_ms=100.0)
    bins = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)

    cfg = Phase6SHDV2Config(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=16, num_dendrites=4, fan_in_per_dendrite=16,
        duration_ms=100.0, dt_ms=1.0, ais_mode="adex",
    )
    net = Phase6SHDV2Network(cfg, seed=62002)
    out_z = net.run_batch(bins, learn=False, zero_spikes_for_readout=True)
    # With zero spikes, logits must equal bias ro_b (all zeros) identically across all trials
    assert np.allclose(out_z["logits"], 0.0, atol=1e-15)


def test_step3_and_step4_eprop_moves_weights_and_runs_cleanly() -> None:
    """Verify Step 3 e-prop moves synaptic weights substantially and Step 4 PV recurrence is stable."""
    tr, te = make_synthetic_shd_smoke_dataset(seed=62003, n_train=32, n_test=16, num_classes=4, num_channels=70, duration_ms=120.0)
    Xtr = np.stack([bin_shd_spikes(s, duration_ms=120.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=120.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in te], axis=0)
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)

    cfg = Phase6SHDV2Config(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=24, num_dendrites=4, fan_in_per_dendrite=16,
        duration_ms=120.0, dt_ms=1.0, ais_mode="adex",
        credit_mode="eprop_symmetric", eta_syn=0.05,
        recurrence_pv_enabled=True,
    )
    res = train_eval_shd_v2(cfg, seed=62003, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte, epochs=3, batch_size=8)
    assert res["oob_events"] == 0
    assert res["nonfinite_events"] == 0
    assert res["w_in_mean_abs_dw"] > 0.01  # Real synaptic learning (vs 0.001 in old broken STDP!)
    assert res["w_ee_mean_abs_dw"] > 0.001
    assert res["test_acc"] > res["test_acc_spikes_zeroed"]


def test_loud_stability_guard_raises_on_oob() -> None:
    """Verify silent clamps are gone: out-of-bounds voltage raises NumericalStabilityError."""
    cfg = Phase6SHDV2Config(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8,
        duration_ms=20.0, dt_ms=1.0, v_guard_max_mV=-60.0,  # Artificially tight bound to trigger guard
    )
    net = Phase6SHDV2Network(cfg, seed=62004)
    x = np.ones((1, 20, 70), dtype=np.float64)
    with pytest.raises(NumericalStabilityError):
        net.run_batch(x, learn=False)


def test_baseline_helper_calls_smoke() -> None:
    # Exercise the exact baseline helper calls used by the v2 benchmark scripts.
    from unified_neuron_synapse.experimental.phase6_shd import (
        build_param_matched_lstm,
        build_param_matched_transformer,
        downsample_binned_for_seq_baseline,
        fit_eval_linear_count_baseline,
        fit_eval_linear_timing_baseline,
        train_eval_torch_baseline,
    )

    tr, te = make_synthetic_shd_smoke_dataset(
        seed=62005, n_train=16, n_test=8, num_classes=4, num_channels=70, duration_ms=100.0
    )
    Xtr = np.stack(
        [bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0
    ).astype(np.float64)
    Xte = np.stack(
        [bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in te], axis=0
    ).astype(np.float64)
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)

    Xtr_seq = downsample_binned_for_seq_baseline(Xtr, seq_len=10, freq_dim=14)
    Xte_seq = downsample_binned_for_seq_baseline(Xte, seq_len=10, freq_dim=14)
    assert Xtr_seq.shape == (16, 10, 14)

    lc = fit_eval_linear_count_baseline(Xtr, ytr, Xte, yte, num_classes=4)
    lt = fit_eval_linear_timing_baseline(Xtr, ytr, Xte, yte, num_classes=4, num_time_bins=5)
    lstm_m = build_param_matched_lstm(input_dim=14, num_classes=4, target_params=2000, seed=62005)
    lstm_r = train_eval_torch_baseline(lstm_m, Xtr_seq, ytr, Xte_seq, yte, epochs=2, batch_size=8, seed=62005)
    trf_m = build_param_matched_transformer(input_dim=14, num_classes=4, target_params=2000, seed=62005)
    trf_r = train_eval_torch_baseline(trf_m, Xtr_seq, ytr, Xte_seq, yte, epochs=2, batch_size=8, seed=62005)

    for r in (lc, lt, lstm_r, trf_r):
        assert 0.0 <= r['test_acc'] <= 1.0


def test_opt_in_refinements_std_and_soft_bounds_homeostasis() -> None:
    # Verify opt-in auditory STD, van Rossum soft bounds, and Turrigiano scaling run cleanly with 0 OOB.
    tr, te = make_synthetic_shd_smoke_dataset(seed=62009, n_train=8, n_test=4, num_classes=4, num_channels=70, duration_ms=100.0)
    Xtr = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in te], axis=0)
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)
    cfg = Phase6SHDV2Config(
        name='Smoke_RefAB', num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=2, fan_in_per_dendrite=8, duration_ms=100.0,
        recurrence_pv_enabled=True, nmda_enabled=True, input_divisive_norm=True,
        stp_u_baseline=0.50, stp_tau_d_ms=450.0, stp_tau_f_ms=20.0,
        soft_weight_bounds=True, homeostatic_scaling_enabled=True, homeostatic_rate=0.01,
        credit_mode='eprop_symmetric', eta_syn=0.03,
    )
    res = train_eval_shd_v2(cfg, seed=62009, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte, epochs=2, batch_size=4)
    assert res['oob_events'] == 0 and res['nonfinite_events'] == 0
    assert abs(res['test_acc_spikes_zeroed'] - 0.25) < 1e-9
    assert res['w_in_mean_abs_dw'] > 0.0


def _load_script_module(filename: str):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_refinement_anchor_equals_benchmark_best_arm_field_by_field() -> None:
    """The refinement Anchor must be exactly the benchmark best arm (only the arm label may differ)."""
    from dataclasses import asdict
    from unified_neuron_synapse.experimental.phase6_shd_v2 import (
        SHD_V2_BENCHMARK_BEST_ARM_NAME,
        shd_v2_benchmark_arm_specs,
        shd_v2_config_differences,
    )

    specs = dict(shd_v2_benchmark_arm_specs())
    bench_best = Phase6SHDV2Config(name=SHD_V2_BENCHMARK_BEST_ARM_NAME, **specs[SHD_V2_BENCHMARK_BEST_ARM_NAME])
    # Values recorded for the benchmark best arm on seeds 62001-62003.
    assert bench_best.adex_substeps == 4
    assert bench_best.use_v061_gate_a_ais is True
    assert bench_best.g_bar_nmda_total_nS == 8.0
    assert bench_best.tau_nmda_decay_ms == 60.0
    assert bench_best.lr_readout == 0.01
    assert bench_best.g_bar_pve_total_nS == 14.0

    worker = _load_script_module("run_v080_phase6_shd_v2_refinement_worker.py")
    arms = {c.name: c for c in worker.build_arms("full")}
    anchor = arms["Anchor_Step4_NMDA_DivNorm_Eprop"]
    a, b = asdict(anchor), asdict(bench_best)
    for field in b:
        if field == "name":
            continue
        assert a[field] == b[field], f"Anchor differs from benchmark best arm in {field}: {a[field]!r} vs {b[field]!r}"
    assert shd_v2_config_differences(a, b) == {}
    h2h = worker.build_arms("h2h_only")
    assert len(h2h) == 1 and shd_v2_config_differences(asdict(h2h[0]), b) == {}

    # Each refinement arm = Anchor + only its own preregistered change.
    allowed = {
        "RefA_AuditorySTD_Eprop": {"stp_enabled", "stp_u_baseline", "stp_tau_d_ms", "stp_tau_f_ms"},
        "RefB_SoftBounds_Homeostasis_Eprop": {
            "soft_weight_bounds", "homeostatic_scaling_enabled",
            "homeostatic_target_spikes_per_neuron", "homeostatic_rate",
        },
        "RefAB_Combined_Eprop": {
            "stp_enabled", "stp_u_baseline", "stp_tau_d_ms", "stp_tau_f_ms",
            "soft_weight_bounds", "homeostatic_scaling_enabled",
            "homeostatic_target_spikes_per_neuron", "homeostatic_rate",
        },
        "RefAB_Combined_Frozen": {
            "stp_enabled", "stp_u_baseline", "stp_tau_d_ms", "stp_tau_f_ms",
            "soft_weight_bounds", "homeostatic_scaling_enabled",
            "homeostatic_target_spikes_per_neuron", "homeostatic_rate",
            "credit_mode", "eta_syn",
        },
    }
    assert set(arms) == {"Anchor_Step4_NMDA_DivNorm_Eprop", *allowed}
    for name, fields in allowed.items():
        diffs = set(shd_v2_config_differences(asdict(arms[name]), a))
        assert diffs <= fields, f"{name} changes fields outside its own refinement: {sorted(diffs - fields)}"
    assert arms["RefA_AuditorySTD_Eprop"].stp_u_baseline == 0.50
    assert arms["RefA_AuditorySTD_Eprop"].stp_tau_d_ms == 450.0
    assert arms["RefB_SoftBounds_Homeostasis_Eprop"].soft_weight_bounds is True
    assert arms["RefAB_Combined_Frozen"].credit_mode == "frozen"
    assert arms["RefAB_Combined_Frozen"].eta_syn == 0.0

    # Consumed seeds from the invalid run are refused.
    assert {62004, 62005, 62006, 62007, 62008} <= set(worker.CONSUMED_SEEDS)


def test_config_difference_detects_misconfigured_anchor() -> None:
    """The field-by-field check flags the 2027-01-01 misconfigured Anchor (default AIS/AdEx settings)."""
    from unified_neuron_synapse.experimental.phase6_shd_v2 import (
        make_shd_v2_benchmark_best_arm_config,
        shd_v2_config_differences,
    )
    best = make_shd_v2_benchmark_best_arm_config().to_dict()
    bad = Phase6SHDV2Config(
        name="Anchor_Step4_NMDA_DivNorm_Eprop", ais_mode="adex", recurrence_pv_enabled=True,
        nmda_enabled=True, g_bar_nmda_total_nS=10.0, tau_nmda_decay_ms=65.0, input_divisive_norm=True,
        credit_mode="eprop_symmetric", eta_syn=0.03, lr_readout=0.02,
    ).to_dict()
    diffs = shd_v2_config_differences(best, bad)
    assert set(diffs) == {
        "adex_substeps", "use_v061_gate_a_ais", "g_bar_nmda_total_nS", "tau_nmda_decay_ms", "lr_readout",
    }
