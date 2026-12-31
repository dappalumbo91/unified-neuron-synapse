"""Phase 5C.8 unit tests: opt-in synapse_overrides, WP2 full diagnostics, default parity, and seed governance."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork


def test_default_config_unchanged_and_overrides_validated():
    cfg = Phase5Config(name="default_5c8_check")
    assert cfg.synapse_overrides is None
    assert cfg.ais_mode == "adex"
    assert cfg.nmda_enabled is False
    assert cfg.synapse_profile == "default"
    assert cfg.fan_in_per_channel == 1

    bad_cfg = Phase5Config(name="bad_ov", precision_mode="cpu_float64", synapse_overrides={"not_a_field": 1.0})
    with pytest.raises(ValueError, match="Unknown synapse_overrides"):
        Phase5TransferNetwork(bad_cfg, model_init_seed=1)


def test_synapse_overrides_scalar_vs_batched_parity():
    torch.set_num_threads(1)
    sb = SeedBundle.from_sweep_seed(2841)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)
    cfg = Phase5Config(
        name="ov_parity",
        routing_mode="learned",
        ais_mode="minimal_na",
        nmda_enabled=False,
        synapse_profile="default",
        fan_in_per_channel=1,
        synapse_overrides={"g_bar_ampa_nS": 55.0},
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        precision_mode="cpu_float64",
    )
    snet = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    assert abs(float(bnet.syn_cfg.g_bar_nS) - 13.75) < 1e-12
    assert float(bnet.syn_cfg.g_bar_nmda_nS) == 0.0
    for i in range(3):
        ex = ds["train_a"][i]
        so = snet.run_trial(ex, learn=True)
        bo = bnet.run_trial_batch([ex], learn=True)[0]
        assert int(so["pred"]) == int(bo["pred"])


def test_record_full_diagnostics_bit_identical_and_well_shaped():
    torch.set_num_threads(1)
    sb = SeedBundle.from_sweep_seed(2841)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)
    cfg = Phase5Config(
        name="diag_parity",
        routing_mode="learned",
        ais_mode="minimal_na",
        nmda_enabled=True,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        temporal_feature_mode="two_window_dend",
        precision_mode="cpu_float64",
    )
    net_a = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    net_b = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    ex = ds["train_b"][0]
    oa = net_a.run_trial_batch([ex], learn=False, record_traces=True, record_full_diagnostics=False)[0]
    ob = net_b.run_trial_batch([ex], learn=False, record_traces=True, record_full_diagnostics=True)[0]
    assert "diagnostics" not in oa
    assert "diagnostics" in ob
    assert int(oa["pred"]) == int(ob["pred"])
    assert np.array_equal(oa["traces"]["v_out"], ob["traces"]["v_out"])
    dg = ob["diagnostics"]
    T = ex.spikes.shape[0]
    assert dg["g_ampa_dend"].shape == (T, net_b.num_out, net_b.K)
    assert dg["g_nmda_dend"].shape == (T, net_b.num_out, net_b.K)
    assert np.all(np.isfinite(dg["g_ampa_dend"]))
    assert np.all(np.isfinite(dg["g_nmda_dend"]))
    assert dg["readout_feat"] is not None and np.all(np.isfinite(dg["readout_feat"]))
    assert dg["readout_logits"] is not None and dg["readout_logits"].shape == (2,)


def test_confirmation_seeds_901_910_absent_from_phase5c8_scripts():
    scripts = sorted(Path("scripts").glob("run_v080_phase5c8_*.py"))
    assert len(scripts) >= 3
    forbidden = re.compile(r"\b(90[1-9]|910)\b")
    for p in scripts:
        txt = p.read_text(encoding="utf-8")
        assert forbidden.search(txt) is None, f"Forbidden confirmation seed found in {p}"
