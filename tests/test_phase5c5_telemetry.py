"""Unit and parity tests for Phase 5C.5 WP3 passive cognitive telemetry observer."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, generate_pair_dataset
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from unified_neuron_synapse.telemetry.cognitive_observer import (
    CognitiveTelemetryObserver,
    compute_spectral_proxies,
)


def test_spectral_proxy_guards_unresolved_low_frequencies() -> None:
    # 60 ms window at dt=0.5 ms -> freq_resolution = 16.67 Hz
    t = np.arange(120) * 0.5
    sig = np.sin(2.0 * np.pi * 60.0 * (t / 1000.0))
    spec = compute_spectral_proxies(sig, dt_ms=0.5)
    assert spec["bands"]["delta_1_4_hz"]["status"] == "unresolved_short_window"
    assert spec["bands"]["theta_4_8_hz"]["status"] == "unresolved_short_window"
    assert spec["bands"]["alpha_8_13_hz"]["status"] == "unresolved_short_window"
    assert spec["bands"]["gamma_30_100_hz"]["status"] == "resolved"
    assert spec["bands"]["gamma_30_100_hz"]["relative_power"] > 0.7


def test_telemetry_observer_zero_perturbation_parity() -> None:
    """Instrumentation on vs off must produce bitwise-identical network and learning state."""
    torch.set_num_threads(1)
    cfg = dataclasses.replace(
        build_phase5c2_configs("cpu_float64")["G_U6_DCaAP_STCConsolidated"],
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
    )
    sb = SeedBundle.from_sweep_seed(821)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)

    net_off = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    net_on = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    obs = CognitiveTelemetryObserver(enabled=True, track_allocations=True)
    obs.start()

    for i in range(6):
        ex = ds["train_a"][i]
        out_off = net_off.run_trial_batch([ex], learn=True)
        out_on = net_on.run_trial_batch([ex], learn=True)
        assert out_off[0]["pred"] == out_on[0]["pred"]
        # Feed passive synthetic slice matching shapes to exercise observer during training
        obs.observe_trial(
            trial_idx=i,
            correct=(out_on[0]["pred"] == int(ex.label)),
            label=int(ex.label),
            dt_ms=net_on.solver_cfg.dt_ms,
            cycle_duration_ms=float(out_on[0].get("ms_per_trial", 1.0)),
            v_dend=np.full((120, 2, 2), -65.0),
            v_soma=np.full((120, 2), -66.0),
            v_ais=np.full((120, 2), -66.5),
            i_syn_dend=np.zeros((120, 2, 2)),
            i_axial_dend_soma=np.zeros((120, 2, 2)),
            i_axial_soma_ais=np.zeros((120, 2)),
            ais_spikes=np.zeros((120, 2)),
            ais_v_thresh_mV=net_on.out_cfg.v_thresh_ais_mV,
            downstream_g_nS=np.zeros((120, 2)),
            downstream_spikes=0,
        )

    obs.stop()
    summary = obs.summarize()
    assert summary["n_trials"] == 6
    assert summary["hardware_resource_metrics"]["energy_joules"] == "not_available_no_verified_hardware_interface"
    assert "NOT literal biological EEG or ECG" in summary["disclaimer"]

    # Exact bitwise parity of all learned and runtime state
    assert float(np.max(np.abs(net_off.routing_logits - net_on.routing_logits))) == 0.0
    assert float(np.max(np.abs(net_off.ro_W - net_on.ro_W))) == 0.0
    assert float(np.max(np.abs(net_off.ro_b - net_on.ro_b))) == 0.0
    assert float(np.max(np.abs(net_off.context_state - net_on.context_state))) == 0.0
    assert float(torch.max(torch.abs(net_off.w - net_on.w)).item()) == 0.0
