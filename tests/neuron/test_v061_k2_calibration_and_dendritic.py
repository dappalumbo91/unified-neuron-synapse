"""v0.6.1 deterministic unit tests for K2 calibration invariants and spatially segregated dendritic inputs."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_v061_k2_calibration as k2c  # noqa: E402
from unified_neuron_synapse.config import NeuronConfig, SolverConfig  # noqa: E402
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1  # noqa: E402


def test_cv_loss_never_rewards_silent_ais() -> None:
    """N/A adaptation (silent AIS) must incur a strictly larger penalty than any finite adaptation error."""
    m_finite_worst = {"fi_mae_hz": 5.0, "rheobase_mae_pA": 100.0, "isi_adapt_ratio_mae": 50.0}
    m_silent = {"fi_mae_hz": 5.0, "rheobase_mae_pA": 100.0, "isi_adapt_ratio_mae": None}
    assert k2c.composite_cv_loss_v061(m_silent) > k2c.composite_cv_loss_v061(m_finite_worst) + 5.0


def test_calibrated_k2_profile_integrity_and_firing() -> None:
    """Calibrated K2 profile is strictly train-only and fires multi-spike trains under somatic current."""
    prof_path = REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_k2_calibrated_v0.6.1.json"
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    assert prof["architecture_version"] == "v0.6.1"
    assert prof["prior_12_donor_holdout_used_for_selection"] is False
    assert prof["cohort_split"]["donor_overlap_count"] == 0
    assert prof["cohort_split"]["train_donors_count"] == 55

    hp = prof["selected_k2_v061_hyperparameters"]
    import run_gate_a_correspondence as ga
    c_list, g_list = ga._build_k2_passive(8.96, 177.6, float(hp["g_ds"]), float(hp["g_sa"]))
    cfg = NeuronConfig(
        num_dendrites=2, point_neuron=False, spike_mode="adex",
        c_dend_pF=c_list[0], c_soma_pF=c_list[2], c_ais_pF=c_list[3],
        g_leak_dend_nS=g_list[0], g_leak_soma_nS=g_list[2], g_leak_ais_nS=g_list[3],
        e_leak_mV=-72.3,
        g_axial_dend_soma_nS=float(hp["g_ds"]),
        g_axial_soma_ais_nS=float(hp["g_sa"]),
        v_thresh_ais_mV=-37.4 + float(hp["v_thresh_offset"]),
        delta_t_ais_mV=float(hp["delta_t"]),
        v_reset_ais_mV=-50.0,
        t_ref_ms=float(hp["t_ref"]),
        a_ais_nS=float(hp["a_ais"]),
        b_ais_pA=float(hp["b_ais"]),
        tau_w_ais_ms=float(hp["tau_w"]),
    )
    neuron = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1, adex_substeps=8, dtype="float64"), batch_size=1)
    i_ext = torch.tensor([[0.0, 0.0, 450.0, 0.0]], dtype=torch.float64)
    spikes = 0
    for _ in range(2000):  # 200 ms
        out = neuron.step(i_ext_pA=i_ext, dt_ms=0.1, adex_enabled=True)
        if bool(out.spikes[0].item()):
            spikes += 1
    assert spikes >= 3, f"Calibrated K2 must fire >= 3 spikes at 450 pA somatic step, got {spikes}"


def test_spatially_segregated_dendritic_selectivity() -> None:
    """K2 resolves branch-specific GABA_A shunting and clustered/distributed NMDA+AMPA; P0 is structurally blind."""
    prof = json.loads(
        (REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_k2_calibrated_v0.6.1.json").read_text(encoding="utf-8")
    )
    res = k2c.run_spatially_segregated_dendritic_test(
        prof["selected_k2_v061_hyperparameters"],
        prof["reference_p0_adex_v060_hyperparameters"],
    )
    ta = res["test_a_clustered_vs_distributed_nmda_ampa"]
    tb = res["test_b_on_branch_vs_off_branch_shunting"]

    assert math.isclose(ta["p0_peak_diff_mV"], 0.0, abs_tol=1e-12)
    assert math.isclose(tb["p0_shunting_selectivity_mV"], 0.0, abs_tol=1e-12)
    assert abs(ta["k2_peak_diff_mV"]) > 1.0
    assert tb["k2_shunting_selectivity_mV"] > 5.0
