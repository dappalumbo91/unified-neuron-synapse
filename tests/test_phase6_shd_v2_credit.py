"""Unit & verification tests for Phase 6 SHD v2 opt-in biological credit assignment (D1 & Burst)."""
from __future__ import annotations

from dataclasses import asdict
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from unified_neuron_synapse.experimental.phase6_shd import bin_shd_spikes, make_synthetic_shd_smoke_dataset
from unified_neuron_synapse.experimental.phase6_shd_v2 import (
    SHD_V2_BENCHMARK_BEST_ARM_NAME,
    Phase6SHDV2Config,
    Phase6SHDV2Network,
    build_validated_neuron_config,
    make_shd_v2_benchmark_best_arm_config,
    shd_v2_benchmark_arm_specs,
    shd_v2_config_differences,
    train_eval_shd_v2,
)
from unified_neuron_synapse.experimental.phase6_shd_v2_credit import (
    BURST_PARAMS,
    D1_PARAMS,
    StarDendriteFeedbackNeuron,
    build_credit_assignment_arms,
)
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1


def _load_script_module(filename: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_star_dendrite_feedback_neuron_equals_unified_neuron_at_unit_scale() -> None:
    """StarDendriteFeedbackNeuron with apical_axial_scale=1.0 must match UnifiedNeuronV1 exactly."""
    cfg = make_shd_v2_benchmark_best_arm_config()
    ncfg, scfg = build_validated_neuron_config(cfg)
    n_ref = UnifiedNeuronV1(config=ncfg, solver=scfg, batch_size=4)
    n_star = StarDendriteFeedbackNeuron(config=ncfg, solver=scfg, batch_size=4, apical_axial_scale=1.0)
    rng = np.random.default_rng(64001)
    for _ in range(25):
        g = torch.tensor(rng.uniform(0.0, 20.0, size=(4, ncfg.num_compartments)), dtype=torch.float64)
        o_ref = n_ref.step_fast(g_ampa_nS=g, dt_ms=1.0)
        o_star = n_star.step_fast(g_ampa_nS=g, dt_ms=1.0)
        assert float(torch.max(torch.abs(o_ref.v_mV - o_star.v_mV)).item()) < 1e-13
        assert torch.equal(o_ref.spikes, o_star.spikes)


def test_credit_flags_off_bit_identical_to_anchor() -> None:
    """When new flags are off, Phase6SHDV2Network must be bit-identical to the legacy e-prop anchor."""
    tr, te = make_synthetic_shd_smoke_dataset(seed=64001, n_train=8, n_test=4, num_classes=4, num_channels=70, duration_ms=100.0)
    Xtr = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in te], axis=0)
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)

    cfg_default = make_shd_v2_benchmark_best_arm_config(
        name="Anchor_Default", num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8, duration_ms=100.0,
    )
    cfg_explicit_off = make_shd_v2_benchmark_best_arm_config(
        name="Anchor_ExplicitOff", num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8, duration_ms=100.0,
        dendritic_error_enabled=False, burst_plasticity_enabled=False, feedback_shuffle=False,
    )
    net_a = Phase6SHDV2Network(cfg_default, seed=64001)
    net_b = Phase6SHDV2Network(cfg_explicit_off, seed=64001)
    out_a = net_a.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
    out_b = net_b.run_batch(Xtr[:4], labels=ytr[:4], learn=True)

    assert np.array_equal(out_a["logits"], out_b["logits"])
    assert np.array_equal(out_a["total_spikes"], out_b["total_spikes"])
    assert torch.equal(net_a.w_in, net_b.w_in)
    assert torch.equal(net_a.w_ee, net_b.w_ee)
    assert torch.equal(net_a.ro_W, net_b.ro_W)
    assert torch.equal(net_a.ro_b, net_b.ro_b)

    res_a = train_eval_shd_v2(cfg_default, seed=64001, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte, epochs=2, batch_size=4)
    res_b = train_eval_shd_v2(cfg_explicit_off, seed=64001, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte, epochs=2, batch_size=4)
    assert res_a["test_acc"] == res_b["test_acc"]
    assert res_a["w_in_mean_abs_dw"] == res_b["w_in_mean_abs_dw"]
    assert res_a["mean_output_spikes"] == res_b["mean_output_spikes"]


def test_credit_arm_configs_field_by_field_isolation() -> None:
    """Anchor equals benchmark best arm field-by-field; each arm differs ONLY in its own preregistered fields."""
    specs = dict(shd_v2_benchmark_arm_specs())
    bench_best = Phase6SHDV2Config(name=SHD_V2_BENCHMARK_BEST_ARM_NAME, **specs[SHD_V2_BENCHMARK_BEST_ARM_NAME])
    arms = {c.name: c for c in build_credit_assignment_arms("benchmark_best")}
    assert len(arms) == 8

    anchor = arms["Anchor_Eprop_Symmetric"]
    a, b = asdict(anchor), asdict(bench_best)
    assert shd_v2_config_differences(a, b) == {}

    d1_keys = set(D1_PARAMS.keys())
    burst_keys = set(BURST_PARAMS.keys())
    allowed = {
        "Control_Frozen": {"credit_mode", "eta_syn"},
        "Control_Eprop_RandomFA": {"credit_mode"},
        "Control_D1_ShuffledFeedback": d1_keys | {"feedback_shuffle"},
        "Control_SomaDelivered": d1_keys | {"feedback_target"},
        "D1_DendriticError": d1_keys,
        "Burst_Payeur": burst_keys,
        "D1_Burst_Combined": d1_keys | burst_keys,
    }
    for arm_name, allowed_fields in allowed.items():
        diffs = set(shd_v2_config_differences(asdict(arms[arm_name]), a).keys())
        assert diffs.issubset(allowed_fields), f"{arm_name} has unexpected diffs vs Anchor: {diffs - allowed_fields}"
        assert diffs, f"{arm_name} must differ from Anchor in at least one field"


def test_d1_and_burst_arms_run_cleanly_with_guards_and_accounting() -> None:
    """All D1, Burst, and control arms run cleanly with 0 OOB/non-finite, spikes-zeroed collapse, and exact accounting."""
    tr, te = make_synthetic_shd_smoke_dataset(seed=64001, n_train=8, n_test=4, num_classes=4, num_channels=70, duration_ms=100.0)
    Xtr = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in te], axis=0)
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)

    for base_cfg in build_credit_assignment_arms("benchmark_best"):
        kw = base_cfg.to_dict()
        kw.update(num_input_channels=70, raw_input_channels=70, num_classes=4, num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8, duration_ms=100.0)
        cfg = Phase6SHDV2Config(**kw)
        net = Phase6SHDV2Network(cfg, seed=64001)
        if cfg.dendritic_error_enabled:
            assert net.accounting().input_synaptic_params == 8 * 3 * 8
            assert float(net.w_in[:, 3, :].abs().max().item()) == 0.0
        else:
            assert net.accounting().input_synaptic_params == 8 * 4 * 8

        res = train_eval_shd_v2(cfg, seed=64001, train_bins=Xtr, y_train=ytr, test_bins=Xte, y_test=yte, epochs=2, batch_size=4)
        assert res["oob_events"] == 0 and res["nonfinite_events"] == 0
        assert abs(res["test_acc_spikes_zeroed"] - 0.25) < 1e-9
        if cfg.credit_mode == "frozen":
            assert res["w_in_mean_abs_dw"] == 0.0
        else:
            assert res["w_in_mean_abs_dw"] >= 0.0
        if cfg.burst_plasticity_enabled:
            assert "mean_burst_fraction" in res
            assert "pathological_burst_fraction" in res
            assert 0.0 <= res["mean_burst_fraction"] <= 1.0


def test_credit_worker_refuses_forbidden_and_old_seeds() -> None:
    """Credit worker must refuse locked, reserved, consumed, and <64001 seeds."""
    worker = _load_script_module("run_v080_phase6_shd_v2_credit_worker.py")
    for bad in (901, 910, 61006, 62001, 62009, 62013, 64000):
        with pytest.raises(ValueError):
            worker.validate_credit_seed(bad, allow_smoke=False)
    assert worker.validate_credit_seed(64001, allow_smoke=False) == 64001


# ==============================================================================
# WIRING AUDIT TESTS (proving every ON mechanism is connected and doing work)
# ==============================================================================

def _small_credit_dataset(seed: int = 64001):
    tr, te = make_synthetic_shd_smoke_dataset(seed=seed, n_train=8, n_test=4, num_classes=4, num_channels=70, duration_ms=100.0)
    Xtr = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in tr], axis=0)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=100.0, dt_ms=1.0, num_channels=70, raw_channels=70)[0] for s in te], axis=0)
    ytr = np.array([s.label for s in tr], dtype=np.int64)
    yte = np.array([s.label for s in te], dtype=np.int64)
    return Xtr, ytr, Xte, yte


def _small_arm(name: str, **overrides) -> Phase6SHDV2Config:
    arms = {c.name: c for c in build_credit_assignment_arms("benchmark_best")}
    kw = arms[name].to_dict()
    kw.update(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8, duration_ms=100.0,
    )
    kw.update(overrides)
    return Phase6SHDV2Config(**kw)


def test_wiring_audit_1_feedback_reaches_apical_and_not_soma_and_vice_versa() -> None:
    """Check 1: Feedback reaches dend_{K-1} in D1 (0 on soma) and reaches soma in SomaDelivered (0 on apical)."""
    Xtr, ytr, _, _ = _small_credit_dataset()
    net_d1 = Phase6SHDV2Network(_small_arm("D1_DendriticError"), seed=64001)
    out_d1 = net_d1.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
    bw_d1 = out_d1["bio_wiring"]
    assert bw_d1["fb_g_apical_mean_nS"] > 1e-4, f"Apical feedback conductance was zero: {bw_d1}"
    assert bw_d1["fb_g_soma_mean_nS"] == 0.0, f"D1 leaked feedback onto soma: {bw_d1}"
    assert bw_d1["apical_v_err_mean_abs_mV"] > 1e-3, f"Apical voltage error was zero: {bw_d1}"

    net_d1_nogain = Phase6SHDV2Network(_small_arm("D1_DendriticError", fb_gain_nS=0.0), seed=64001)
    out_nogain = net_d1_nogain.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
    assert out_nogain["bio_wiring"]["fb_g_apical_mean_nS"] == 0.0
    assert bw_d1["apical_v_err_mean_abs_mV"] > out_nogain["bio_wiring"]["apical_v_err_mean_abs_mV"]

    net_soma = Phase6SHDV2Network(_small_arm("Control_SomaDelivered"), seed=64001)
    out_soma = net_soma.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
    bw_s = out_soma["bio_wiring"]
    assert bw_s["fb_g_soma_mean_nS"] > 1e-4, f"Soma feedback conductance was zero: {bw_s}"
    assert bw_s["fb_g_apical_mean_nS"] == 0.0, f"Soma control leaked feedback onto apical: {bw_s}"
    # Both arms now derive the teaching signal from the same apical voltage difference.
    assert bw_s["soma_v_err_mean_abs_mV"] == 0.0, f"Soma control used a separate somatic error: {bw_s}"
    assert bw_s["apical_v_err_mean_abs_mV"] > 0.0, f"Soma control apical error was absent: {bw_s}"


def test_wiring_audit_2_dendritic_error_drives_dw_and_differs_from_eprop() -> None:
    """Check 2: Dendrite-vs-soma/AIS error is nonzero, drives per-pathway |dw|, and differs from e-prop."""
    Xtr, ytr, _, _ = _small_credit_dataset()
    net_anc = Phase6SHDV2Network(_small_arm("Anchor_Eprop_Symmetric"), seed=64001)
    w_in_0_a = net_anc.w_in.clone()
    w_ee_0_a = net_anc.w_ee.clone()
    net_anc.run_batch(Xtr[:4], labels=ytr[:4], learn=True)

    net_d1 = Phase6SHDV2Network(_small_arm("D1_DendriticError"), seed=64001)
    w_in_0_d = net_d1.w_in.clone()
    w_ee_0_d = net_d1.w_ee.clone()
    out_d1 = net_d1.run_batch(Xtr[:4], labels=ytr[:4], learn=True)

    assert out_d1["bio_wiring"]["teach_signal_mean_abs"] > 1e-4
    dw_in_d1 = float(torch.abs(net_d1.w_in[:, :3, :] - w_in_0_d[:, :3, :]).mean().item())
    dw_ee_d1 = float(torch.abs(net_d1.w_ee - w_ee_0_d)[net_d1.ee_mask > 0.5].mean().item())
    assert dw_in_d1 > 1e-4, f"D1 w_in |dw| too small: {dw_in_d1}"
    assert dw_ee_d1 > 1e-4, f"D1 w_ee |dw| too small: {dw_ee_d1}"
    assert float(torch.abs(net_d1.w_in[:, :3, :] - net_anc.w_in[:, :3, :]).max().item()) > 1e-4
    assert float(torch.abs(net_d1.w_ee - net_anc.w_ee).max().item()) > 1e-4


def test_wiring_audit_3_burst_detector_and_gate_change_plasticity() -> None:
    """Check 3: Burst detector fires at a plausible rate and BAC burst gate changes plasticity."""
    Xtr, ytr, _, _ = _small_credit_dataset()
    for arm_name in ("Burst_Payeur", "D1_Burst_Combined"):
        net_on = Phase6SHDV2Network(_small_arm(arm_name), seed=64001)
        w0_on = net_on.w_in.clone()
        out_on = net_on.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
        bw_on = out_on["bio_wiring"]

        net_off = Phase6SHDV2Network(_small_arm(arm_name, bac_gain_nS=0.0), seed=64001)
        w0_off = net_off.w_in.clone()
        out_off = net_off.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
        bw_off = out_off["bio_wiring"]

        assert bw_on["bac_g_mean_nS"] > 1e-4, f"{arm_name} BAC conductance was zero"
        assert bw_off["bac_g_mean_nS"] == 0.0
        assert bw_on["train_event_spikes"] > 0
        assert bw_on["train_burst_spikes"] > 0, f"{arm_name} produced 0 bursts during training"
        assert 0.0 < bw_on["train_burst_fraction"] < 0.90, f"Implausible burst fraction: {bw_on['train_burst_fraction']}"
        dw_on = float(torch.abs(net_on.w_in[:, : net_on.K_basal, :] - w0_on[:, : net_on.K_basal, :]).mean().item())
        dw_off = float(torch.abs(net_off.w_in[:, : net_off.K_basal, :] - w0_off[:, : net_off.K_basal, :]).mean().item())
        w_diff = float(torch.abs(net_on.w_in[:, : net_on.K_basal, :] - net_off.w_in[:, : net_off.K_basal, :]).max().item())
        assert dw_on > 1e-4
        assert w_diff > 1e-4 or abs(dw_on - dw_off) > 1e-5, f"{arm_name} burst gate had no effect on weights"


def test_wiring_audit_4_all_on_arms_differ_from_anchor_and_controls_differ() -> None:
    """Check 4: Every ON arm differs from Anchor in trained weights and test logits; controls differ from true feedback."""
    Xtr, ytr, Xte, _ = _small_credit_dataset()
    trained = {}
    for arm_name in (
        "Anchor_Eprop_Symmetric", "Control_Frozen", "Control_Eprop_RandomFA",
        "Control_D1_ShuffledFeedback", "Control_SomaDelivered",
        "D1_DendriticError", "Burst_Payeur", "D1_Burst_Combined",
    ):
        net = Phase6SHDV2Network(_small_arm(arm_name), seed=64001)
        w0 = net.w_in.clone()
        net.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
        net.run_batch(Xtr[4:], labels=ytr[4:], learn=True)
        te_out = net.run_batch(Xte, learn=False)
        trained[arm_name] = (net.w_in.clone(), w0, te_out["logits"].copy())

    # Frozen must have exact 0 synaptic weight change
    assert float(torch.abs(trained["Control_Frozen"][0] - trained["Control_Frozen"][1]).max().item()) == 0.0

    # Every ON arm must differ from Anchor in weights & test logits
    anc_w, _, anc_l = trained["Anchor_Eprop_Symmetric"]
    for name in ("Control_Eprop_RandomFA", "Control_SomaDelivered", "D1_DendriticError", "Burst_Payeur", "D1_Burst_Combined"):
        w, _, lg = trained[name]
        assert float(torch.abs(w[:, :3, :] - anc_w[:, :3, :]).max().item()) > 1e-4, f"{name} weights identical to Anchor"
        assert float(np.max(np.abs(lg - anc_l))) > 1e-4, f"{name} test logits identical to Anchor"

    # Shuffled-feedback and Soma-delivered must differ from D1_DendriticError
    d1_w, _, d1_l = trained["D1_DendriticError"]
    for ctrl in ("Control_D1_ShuffledFeedback", "Control_SomaDelivered"):
        cw, _, cl = trained[ctrl]
        assert float(torch.abs(cw[:, :3, :] - d1_w[:, :3, :]).max().item()) > 1e-4, f"{ctrl} identical to D1"
        assert float(np.max(np.abs(cl - d1_l))) > 1e-4, f"{ctrl} logits identical to D1"


def test_wiring_audit_5_midrun_signal_ablation_changes_outcome() -> None:
    """Check 5: Zeroing the new biological signal mid-run (step >= T//2) changes trained weights & test logits."""
    Xtr, ytr, Xte, _ = _small_credit_dataset()
    for arm_name in ("D1_DendriticError", "Burst_Payeur", "D1_Burst_Combined"):
        net_full = Phase6SHDV2Network(_small_arm(arm_name), seed=64001)
        net_full.run_batch(Xtr[:4], labels=ytr[:4], learn=True, zero_bio_signal_after_step=-1)
        lg_full = net_full.run_batch(Xte, learn=False)["logits"]

        net_abl = Phase6SHDV2Network(_small_arm(arm_name), seed=64001)
        net_abl.run_batch(Xtr[:4], labels=ytr[:4], learn=True, zero_bio_signal_after_step=50)
        lg_abl = net_abl.run_batch(Xte, learn=False)["logits"]

        w_diff = float(torch.abs(net_full.w_in[:, : net_full.K_basal, :] - net_abl.w_in[:, : net_abl.K_basal, :]).max().item())
        l_diff = float(np.max(np.abs(lg_full - lg_abl)))
        assert w_diff > 1e-4, f"{arm_name} mid-run ablation had no effect on weights"
        assert l_diff > 1e-4, f"{arm_name} mid-run ablation had no effect on test logits"


def test_wiring_audit_7_no_disconnected_flags_or_dead_parameters() -> None:
    """Check 7: Static + dynamic audit ensuring every new config flag/parameter is read and causally active."""
    root = Path(__file__).resolve().parents[1] / "src" / "unified_neuron_synapse" / "experimental"
    src_v2 = (root / "phase6_shd_v2.py").read_text(encoding="utf-8")
    src_cr = (root / "phase6_shd_v2_credit.py").read_text(encoding="utf-8")

    new_fields = [
        "dendritic_error_enabled", "feedback_target", "feedback_shuffle", "apical_axial_scale",
        "fb_delay_ms", "tau_fb_ms", "fb_gain_nS", "dend_error_v_scale_mV",
        "burst_plasticity_enabled", "burst_isi_ms", "tau_bac_ms", "bac_gain_nS",
        "burst_p_init", "burst_baseline_alpha",
    ]
    for f in new_fields:
        assert f"config.{f}" in src_v2 or f"self.cfg.{f}" in src_v2, f"Disconnected config field not read in phase6_shd_v2.py: {f}"
    assert "self.apical_axial_scale" in src_cr and "g_ds_vec" in src_cr, "apical_axial_scale not wired to StarDendriteFeedbackNeuron solver"

    # Dynamic sensitivity check: perturbing each numeric knob must change resulting weights/state
    Xtr, ytr, _, _ = _small_credit_dataset()
    d1_base = Phase6SHDV2Network(_small_arm("D1_DendriticError"), seed=64001)
    o1_base = d1_base.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
    d1_base.run_batch(Xtr[4:], labels=ytr[4:], learn=True)
    for field, val in [("apical_axial_scale", 0.80), ("fb_delay_ms", 25.0), ("tau_fb_ms", 80.0), ("fb_gain_nS", 12.0), ("dend_error_v_scale_mV", 2.0)]:
        n2 = Phase6SHDV2Network(_small_arm("D1_DendriticError", **{field: val}), seed=64001)
        o2 = n2.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
        n2.run_batch(Xtr[4:], labels=ytr[4:], learn=True)
        w_diff = float(torch.abs(n2.w_in[:, :3, :] - d1_base.w_in[:, :3, :]).max().item())
        v_diff = abs(o2["bio_wiring"]["apical_v_err_mean_abs_mV"] - o1_base["bio_wiring"]["apical_v_err_mean_abs_mV"])
        t_diff = abs(o2["bio_wiring"]["teach_signal_mean_abs"] - o1_base["bio_wiring"]["teach_signal_mean_abs"])
        assert (w_diff > 1e-6) and (v_diff > 1e-9 or t_diff > 1e-9), f"Dead D1 parameter detected: {field}={val} w_diff={w_diff} v_diff={v_diff} t_diff={t_diff}"

    b_base = Phase6SHDV2Network(_small_arm("Burst_Payeur"), seed=64001)
    b_base.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
    for field, val in [("burst_isi_ms", 40.0), ("tau_bac_ms", 30.0), ("bac_gain_nS", 0.0), ("burst_p_init", 0.60), ("burst_baseline_alpha", 0.50)]:
        n2 = Phase6SHDV2Network(_small_arm("Burst_Payeur", **{field: val}), seed=64001)
        n2.run_batch(Xtr[:4], labels=ytr[:4], learn=True)
        w_diff = float(torch.abs(n2.w_in - b_base.w_in).max().item())
        p_diff = float(torch.abs(n2.burst_p_bar - b_base.burst_p_bar).max().item())
        assert (w_diff > 1e-6) or (p_diff > 1e-6), f"Dead Burst parameter detected: {field}={val} had 0 effect"


def test_wiring_audit_8_feedback_content_and_ei_balance() -> None:
    """Audit Check 8: True vs shuffled & label-flipped feedback must drive distinct, balanced dw (no DC bias)."""
    rng = np.random.default_rng(708)
    X = (rng.random((6, 120, 40)) < 0.08).astype(np.uint8)
    y = rng.integers(0, 20, size=6, dtype=np.int64)
    y_flip = (y + 1) % 20
    arms = {c.name: c for c in build_credit_assignment_arms("benchmark_best")}
    small = dict(num_input_channels=40, raw_input_channels=40, num_neurons=16, duration_ms=120.0, readout_windows=4)
    d1_kw = dict(arms["D1_DendriticError"].to_dict(), **small)
    shuf_kw = dict(arms["Control_D1_ShuffledFeedback"].to_dict(), **small)

    def _run_dw(cfg_dict: dict, labels: np.ndarray) -> tuple[np.ndarray, Phase6SHDV2Network]:
        net = Phase6SHDV2Network(Phase6SHDV2Config(**cfg_dict), seed=708)
        w0 = net.w_in.clone()
        net.run_batch(X, labels=labels, learn=True)
        dw = (net.w_in[:, :net.K_basal, :] - w0[:, :net.K_basal, :]).detach().cpu().numpy().reshape(-1)
        return dw, net

    dw_true, _ = _run_dw(d1_kw, y)
    dw_shuf, n_shuf = _run_dw(shuf_kw, y)
    dw_flip, _ = _run_dw(d1_kw, y_flip)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # No positive DC bias from AMPA vs GABA_A driving-force asymmetry
    dc_ratio = abs(float(dw_true.mean())) / (float(np.abs(dw_true).mean()) + 1e-12)
    assert dc_ratio < 0.45, f"D1 weight updates have excessive common-mode DC bias: ratio={dc_ratio:.3f}"
    # True vs shuffled feedback must diverge elementwise
    assert _cos(dw_true, dw_shuf) < 0.40, f"True and shuffled D1 dw are too aligned: cos={_cos(dw_true, dw_shuf):.3f}"
    assert float(np.max(np.abs(dw_true - dw_shuf))) > 1e-3
    # Label-dependent readout error must drive dw (not just spiking activity)
    assert _cos(dw_true, dw_flip) < 0.45, f"True and label-flipped D1 dw are too aligned: cos={_cos(dw_true, dw_flip):.3f}"
    assert float(np.max(np.abs(dw_true - dw_flip))) > 1e-3
    # Shuffle permutation must actually permute neurons
    perm = n_shuf.fb_shuffle_perm.detach().cpu().numpy()
    assert int(np.sum(perm != np.arange(len(perm)))) >= len(perm) // 2

def _trace_credit_arm(cfg, X, y, seed=64001):
    """Record actual solver inputs and local teaching-signal values without changing the simulation."""
    import sys as _sys
    import inspect
    import unified_neuron_synapse.experimental.phase6_shd_v2 as v2

    traces = {"conductances": [], "teaching": [], "neurons": []}

    class RecordingStar(StarDendriteFeedbackNeuron):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            traces["neurons"].append(self)

        def _record(self, kwargs):
            ga = kwargs.get("g_ampa_nS")
            gg = kwargs.get("g_gaba_a_nS")
            traces["conductances"].append((
                None if ga is None else ga.detach().clone(),
                None if gg is None else gg.detach().clone(),
            ))

        def step_fast(self, *args, **kwargs):
            self._record(kwargs)
            out = super().step_fast(*args, **kwargs)
            traces.setdefault("outputs", []).append(out.v_mV.detach().clone())
            return out

        def step(self, *args, **kwargs):
            self._record(kwargs)
            out = super().step(*args, **kwargs)
            traces.setdefault("outputs", []).append(out.v_mV.detach().clone())
            return out

    code = inspect.unwrap(v2.Phase6SHDV2Network.run_batch).__code__

    def local_trace(frame, event, arg):
        if event == "line" and "teach_t" in frame.f_locals and frame.f_lineno == _teach_line:
            loc = frame.f_locals
            traces["teaching"].append({
                k: loc[k].detach().clone()
                for k in ("teach_t", "v_diff_ap", "v_pred", "v_ap_now", "v_soma_now", "L_now")
                if k in loc
            })
            traces["predictor"] = (float(loc.get("decay_pred", 0.0)), float(loc.get("ap_leak_w", 0.0)), float(loc.get("ap_soma_w", 0.0)))
        return local_trace

    def global_trace(frame, event, arg):
        if (frame.f_code.co_name, frame.f_code.co_filename, frame.f_code.co_firstlineno) == (code.co_name, code.co_filename, code.co_firstlineno):
            return local_trace
        return None

    lines, start = inspect.getsourcelines(v2.Phase6SHDV2Network.run_batch)
    found = [start + i for i, ln in enumerate(lines) if "_teach_abs_sum += " in ln]
    assert len(found) == 1
    _teach_line = found[0]

    net = Phase6SHDV2Network(cfg, seed=seed)
    old_cls = v2.StarDendriteFeedbackNeuron
    old_trace = _sys.gettrace()
    try:
        v2.StarDendriteFeedbackNeuron = RecordingStar
        _sys.settrace(global_trace)
        out = net.run_batch(X, labels=y, learn=True)
    finally:
        _sys.settrace(old_trace)
        v2.StarDendriteFeedbackNeuron = old_cls
    return net, out, traces


def test_soma_control_matches_d1_structure_except_injection_site() -> None:
    """Control_SomaDelivered is a single-variable control: only the feedback injection compartment differs."""
    for profile in ("benchmark_best", "ref_a", "ref_b", "ref_ab"):
        arms = {c.name: c for c in build_credit_assignment_arms(profile)}
        d1, soma = arms["D1_DendriticError"], arms["Control_SomaDelivered"]
        dd, sd = d1.to_dict(), soma.to_dict()
        assert {k for k in dd if k != "name" and dd[k] != sd[k]} == {"feedback_target"}
        assert dd["feedback_target"] == "apical" and sd["feedback_target"] == "soma"
        full_d1 = Phase6SHDV2Network(d1, seed=707)
        full_soma = Phase6SHDV2Network(soma, seed=707)
        assert full_d1.accounting() == full_soma.accounting()
        assert full_d1.K_basal == full_soma.K_basal == full_d1.K - 1
        for key, val in vars(full_d1).items():
            other = getattr(full_soma, key)
            if isinstance(val, torch.Tensor):
                assert isinstance(other, torch.Tensor) and torch.equal(val, other), f"{profile}: initial {key} differs"
            elif isinstance(val, np.ndarray):
                assert np.array_equal(val, other), f"{profile}: initial {key} differs"

    Xtr, ytr, _, _ = _small_credit_dataset()
    X, y = Xtr[:4], ytr[:4]
    n_d, o_d, t_d = _trace_credit_arm(_small_arm("D1_DendriticError"), X, y)
    n_s, o_s, t_s = _trace_credit_arm(_small_arm("Control_SomaDelivered"), X, y)

    for n in (n_d, n_s):
        assert n.use_apical_segregation
        assert n.K_basal == n.K - 1
        assert torch.count_nonzero(n.w_in[:, n.K - 1, :]) == 0
    assert n_d.accounting() == n_s.accounting()
    assert n_d.K_basal == n_s.K_basal
    for key in ("conn_idx", "ee_mask", "ee_branch"):
        assert torch.equal(getattr(n_d, key), getattr(n_s, key)), key
    for key in ("g_bar_ampa_edge", "g_bar_nmda_edge", "g_bar_ee_edge", "g_bar_ee_nmda_edge"):
        assert getattr(n_d, key) == getattr(n_s, key), key

    nd, ns = t_d["neurons"][0], t_s["neurons"][0]
    assert isinstance(nd, StarDendriteFeedbackNeuron) and isinstance(ns, StarDendriteFeedbackNeuron)
    assert nd.apical_axial_scale == ns.apical_axial_scale == 0.20
    assert torch.equal(nd.g_ds_vec, ns.g_ds_vec)
    assert torch.equal(nd.G_ax, ns.G_ax)
    assert t_d["predictor"] == t_s["predictor"]

    K = n_d.K
    soma_idx = nd.soma_idx
    assert len(t_d["teaching"]) == len(t_s["teaching"]) == X.shape[1]
    assert len(t_d["conductances"]) == len(t_s["conductances"]) == X.shape[1]

    # Both teaching signals are the same apical voltage minus the passive apical prediction.
    for n, t in ((n_d, t_d), (n_s, t_s)):
        decay, leak_w, soma_w = t["predictor"]
        nc = n.neuron_cfg
        prev = torch.full((X.shape[0], n.N), float(nc.e_leak_mV), dtype=torch.float64)
        B = X.shape[0]
        for step, rec in enumerate(t["teaching"]):
            v = t["outputs"][step].view(B, n.N, -1)
            v_eq = leak_w * float(nc.e_leak_mV) + soma_w * v[:, :, soma_idx]
            prev = prev * decay + (1.0 - decay) * v_eq
            assert torch.allclose(rec["v_pred"], prev, atol=1e-12, rtol=0)
            expected = torch.tanh((v[:, :, K - 1] - prev) / float(n.cfg.dend_error_v_scale_mV))
            assert torch.allclose(rec["teach_t"], expected, atol=1e-12, rtol=0)
    assert o_d["bio_wiring"]["soma_v_err_mean_abs_mV"] == 0.0
    assert o_s["bio_wiring"]["soma_v_err_mean_abs_mV"] == 0.0

    # Before delayed feedback arrives, all solver conductances and teaching signals are identical.
    delay = int(round(n_d.cfg.fb_delay_ms / n_d.cfg.dt_ms))
    for step in range(delay):
        for a, b in zip(t_d["conductances"][step], t_s["conductances"][step]):
            assert (a is None and b is None) or torch.equal(a, b)
        assert torch.equal(t_d["teaching"][step]["teach_t"], t_s["teaching"][step]["teach_t"])

    # The first step carrying feedback injects the same conductance into dend_3 versus soma.
    first = delay
    B = X.shape[0]
    ncomp = nd.cfg.num_compartments
    B_shape = (B, n_d.N, ncomp)
    dv = [g.view(B_shape) for g in t_d["conductances"][first]]
    sv = [g.view(B_shape) for g in t_s["conductances"][first]]
    apical_delta = dv[0][:, :, K - 1] + dv[1][:, :, K - 1] - sv[0][:, :, K - 1] - sv[1][:, :, K - 1]
    soma_delta = sv[0][:, :, soma_idx] + sv[1][:, :, soma_idx] - dv[0][:, :, soma_idx] - dv[1][:, :, soma_idx]
    assert float(apical_delta.abs().max()) > 0.0
    assert torch.allclose(apical_delta, soma_delta, atol=1e-12, rtol=0)
    assert torch.equal(dv[0][:, :, K - 1], sv[0][:, :, soma_idx])
    assert torch.allclose(
        dv[1][:, :, K - 1] - sv[1][:, :, K - 1],
        sv[1][:, :, soma_idx] - dv[1][:, :, soma_idx],
        atol=1e-12, rtol=0,
    )
    for c in range(ncomp):
        if c not in (K - 1, soma_idx):
            assert torch.equal(dv[0][:, :, c], sv[0][:, :, c])
            assert torch.equal(dv[1][:, :, c], sv[1][:, :, c])

    # With feedback disabled, moving the injection site has no effect at all.
    nets = []
    outs = []
    for name in ("D1_DendriticError", "Control_SomaDelivered"):
        n = Phase6SHDV2Network(_small_arm(name, fb_gain_nS=0.0), seed=64001)
        outs.append(n.run_batch(X, labels=y, learn=True))
        nets.append(n)
    assert torch.equal(nets[0].w_in, nets[1].w_in)
    assert torch.equal(nets[0].w_ee, nets[1].w_ee)
    assert np.array_equal(outs[0]["logits"], outs[1]["logits"])


def test_wiring_audit_6_worker_verifies_and_saves_resolved_configs(tmp_path, monkeypatch, capsys) -> None:
    """Check 6: worker logs full configs, rejects mismatches, and saves the configs used for training."""
    import json
    worker = _load_script_module("run_v080_phase6_shd_v2_credit_worker.py")
    Xtr, ytr, Xte, yte = _small_credit_dataset()

    tr, te = make_synthetic_shd_smoke_dataset(seed=64001, n_train=8, n_test=4, num_classes=4, num_channels=70, duration_ms=100.0)
    binned = {id(s): Xtr[i] for i, s in enumerate(tr)}
    binned.update({id(s): Xte[i] for i, s in enumerate(te)})
    monkeypatch.setattr(worker, "find_shd_files", lambda _: ("train", "test"))
    monkeypatch.setattr(worker, "load_shd_split", lambda path, max_samples, seed: tr if path == "train" else te)
    monkeypatch.setattr(worker, "bin_shd_spikes", lambda s, **kw: (binned[id(s)],))

    real_assert = worker.assert_credit_arm_config
    arms = [_small_arm("Anchor_Eprop_Symmetric"), _small_arm("D1_DendriticError"), _small_arm("Control_SomaDelivered")]
    monkeypatch.setattr(worker, "build_arms", lambda anchor_profile="benchmark_best": arms)

    shrink = dict(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8, duration_ms=100.0,
    )
    full = {c.name: c.to_dict() for c in build_credit_assignment_arms("benchmark_best")}

    def restricted_assert(cfg, anchor_profile, saved=None):
        # Map the reduced dimensions back to the full intended config, then use the real verifier.
        actual = dict(cfg.to_dict() if saved is None else saved)
        restored = dict(actual)
        for k, v in shrink.items():
            if actual.get(k) != v:
                raise RuntimeError(f"Resolved config mismatch for {cfg.name}: {k}")
            restored[k] = full[cfg.name][k]
        real_assert(Phase6SHDV2Config(**full[cfg.name]), anchor_profile, saved=restored)
        return actual

    # Full-size configs: verify the actual verifier against every arm and profile.
    checked = 0
    for profile in ("benchmark_best", "ref_a", "ref_b", "ref_ab"):
        for c in build_credit_assignment_arms(profile):
            assert real_assert(c, profile) == c.to_dict()
            bad = c.to_dict()
            bad["apical_axial_scale"] = 0.73
            with pytest.raises(RuntimeError, match="Resolved config mismatch"):
                real_assert(c, profile, saved=bad)
            checked += 1
    assert checked == 32

    monkeypatch.setattr(worker, "assert_credit_arm_config", restricted_assert)
    worker.run_seed(
        seed=64001, anchor_profile="benchmark_best", shd_dir=tmp_path, work_dir=tmp_path,
        n_train=8, n_test=4, epochs=1, batch_size=8, smoke=False,
    )
    log = capsys.readouterr().out
    saved = json.loads((tmp_path / "V0_8_0_PHASE6_SHD_V2_CREDIT_SEED_64001.json").read_text(encoding="utf-8"))["record"]["arms"]
    for c in arms:
        assert f"Full resolved config {c.name}:" in log
        assert saved[c.name]["config"] == json.loads(json.dumps(c.to_dict()))
        assert saved[c.name]["credit_implementation"] == worker.CREDIT_IMPLEMENTATION
    a = saved["D1_DendriticError"]["resolved_credit_structure"]
    b = saved["Control_SomaDelivered"]["resolved_credit_structure"]
    assert {k for k in a if a[k] != b[k]} == {"feedback_injection"}
    assert saved["D1_DendriticError"]["accounting"] == saved["Control_SomaDelivered"]["accounting"]
