"""Phase 5C.7 unit tests: opt-in minimal_na AIS, co-localized NMDA, synapse profiles, and fan-in."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from unified_neuron_synapse.config import NeuronConfig, SolverConfig, SynapseConfig
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from unified_neuron_synapse.synapse.dynamic_synapse import DynamicSynapseV1
from unified_neuron_synapse.synapse.profiles import SYNAPSE_PROFILES, get_synapse_profile


def test_default_flags_off_and_profiles_registered():
    cfg = Phase5Config(name="default_check")
    assert cfg.ais_mode == "adex"
    assert cfg.minimal_na_substeps == 10
    assert cfg.synapse_profile == "default"
    assert cfg.nmda_enabled is False
    assert cfg.nmda_g_bar_nS is None
    assert cfg.fan_in_per_channel == 1

    for name in ("default", "human_l23_hunt_slowap_like", "human_l23_planert_fastap_like"):
        p = get_synapse_profile(name)
        assert p.name == name
        assert p.g_bar_ampa_nS > 0.0
    with pytest.raises(ValueError):
        get_synapse_profile("nonexistent_profile")


def test_colocalized_nmda_off_by_default_and_active_when_enabled():
    solver = SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64")
    syn_off = DynamicSynapseV1(SynapseConfig(g_bar_nS=2.0), solver, num_synapses=1)
    syn_on = DynamicSynapseV1(
        SynapseConfig(g_bar_nS=2.0, g_bar_nmda_nS=4.35, tau_rise_nmda_ms=2.0, tau_decay_nmda_ms=60.0),
        solver,
        num_synapses=1,
    )
    syn_off.on_presynaptic_spike(0, 1.0)
    syn_on.on_presynaptic_spike(0, 1.0)
    peak_nmda = 0.0
    for _ in range(20):
        g_off = syn_off.step(dt_ms=0.5)
        g_on = syn_on.step(dt_ms=0.5)
        assert float(torch.max(torch.abs(g_off - g_on)).item()) == 0.0
        assert float(syn_off.conductance_nmda_nS.item()) == 0.0
        peak_nmda = max(peak_nmda, float(syn_on.conductance_nmda_nS.item()))
    assert peak_nmda > 0.5


def test_minimal_na_ais_fires_cleanly_without_nan():
    solver = SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64")
    ncfg = NeuronConfig(num_dendrites=4, spike_mode="minimal_na", minimal_na_substeps=10)
    neuron = UnifiedNeuronV1(ncfg, solver, batch_size=1, device="cpu")
    ga = torch.zeros((1, neuron.n_comp), dtype=torch.float64)
    ga[0, :4] = 15.0
    spks = 0
    for _ in range(40):
        out = neuron.step(g_ampa_nS=ga, dt_ms=0.5)
        assert torch.all(torch.isfinite(out.v_mV))
        if bool(out.spikes[0].item()):
            spks += 1
            assert np.isfinite(float(out.spike_times_ms[0].item()))
    assert spks >= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ais_mode="adex", nmda_enabled=False, synapse_profile="default", fan_in_per_channel=1, routing_mode="learned"),
        dict(ais_mode="minimal_na", nmda_enabled=False, synapse_profile="default", fan_in_per_channel=1, routing_mode="learned"),
        dict(ais_mode="minimal_na", nmda_enabled=True, synapse_profile="default", fan_in_per_channel=1, routing_mode="learned"),
        dict(ais_mode="minimal_na", nmda_enabled=True, synapse_profile="human_l23_hunt_slowap_like", fan_in_per_channel=8, routing_mode="learned"),
        dict(ais_mode="minimal_na", nmda_enabled=True, synapse_profile="human_l23_planert_fastap_like", fan_in_per_channel=8, routing_mode="fixed_one_per_dendrite"),
    ],
)
def test_scalar_vs_batched_parity_optin_5c7(kwargs):
    torch.set_num_threads(1)
    sb = SeedBundle.from_sweep_seed(831)
    ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb)
    cfg = Phase5Config(
        name="parity_5c7",
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        precision_mode="cpu_float64",
        **kwargs,
    )
    snet = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    for i in range(4):
        ex = ds["train_a"][i]
        so = snet.run_trial(ex, learn=True)
        bo = bnet.run_trial_batch([ex], learn=True)[0]
        assert so["pred"] == bo["pred"]
    ws = np.array([float(s.w.item()) for s in snet.core.net.synapses])
    wb = bnet.w[0].detach().cpu().numpy()
    assert float(np.max(np.abs(ws - wb))) <= 1e-12
    if snet.routing_logits is not None:
        assert float(np.max(np.abs(snet.routing_logits - bnet.routing_logits[0]))) <= 1e-12
    se = snet.evaluate_trials(ds["test_a"][:8], use_oracle_context=False)
    be = bnet.evaluate_trials_batch([ds["test_a"][:8]], use_oracle_context=False)[0]
    assert abs(float(se["acc"]) - float(be["acc"])) == 0.0


def test_calibrated_hunt_and_planert_epsp_ppr_in_engine():
    torch.set_num_threads(1)
    dt = 0.5
    solver = SolverConfig(dt_ms=dt, adex_substeps=4, dtype="float64")
    k4_out = NeuronConfig(
        num_dendrites=4, spike_mode="adex",
        c_dend_pF=17.5, g_leak_dend_nS=1.0, g_axial_dend_soma_nS=6.0,
        c_soma_pF=90.0, g_leak_soma_nS=4.3, c_ais_pF=23.0, g_leak_ais_nS=1.0,
        g_axial_soma_ais_nS=40.0, a_ais_nS=1.0, b_ais_pA=20.0, tau_w_ais_ms=80.0,
    )

    def run_epsp(prof, times, nmda=True):
        scfg = SynapseConfig(
            g_bar_nS=prof.g_bar_ampa_nS, delay_ms=prof.delay_ms,
            u_baseline=prof.u_baseline, tau_d_ms=prof.tau_d_ms, tau_f_ms=prof.tau_f_ms,
            tau_decay_ms=prof.tau_decay_ampa_ms, tau_rise_ms=prof.tau_rise_ampa_ms,
            g_bar_nmda_nS=prof.g_bar_nmda_nS if nmda else 0.0,
            tau_rise_nmda_ms=prof.tau_rise_nmda_ms, tau_decay_nmda_ms=prof.tau_decay_nmda_ms,
        )
        n = UnifiedNeuronV1(k4_out, solver, batch_size=1)
        syn = DynamicSynapseV1(scfg, solver, num_synapses=1)
        vs = []
        ptr = 0
        for ti in range(int(round(120.0 / dt))):
            tn = (ti + 1) * dt
            while ptr < len(times) and times[ptr] <= tn + 1e-12:
                syn.on_presynaptic_spike(0, times[ptr]); ptr += 1
            ga = torch.zeros((1, n.n_comp), dtype=torch.float64)
            gn = torch.zeros_like(ga)
            ga[0, 0] = syn.step(dt_ms=dt)[0]
            gn[0, 0] = syn.conductance_nmda_nS[0]
            vs.append(float(n.step(g_ampa_nS=ga, g_nmda_nS=gn, dt_ms=dt).v_mV[0, n.soma_idx].item()) - k4_out.e_leak_mV)
        return vs

    hunt = get_synapse_profile("human_l23_hunt_slowap_like")
    v_h = run_epsp(hunt, [5.0], nmda=True)
    v_h_ap5 = run_epsp(hunt, [5.0], nmda=False)
    pk_h = max(v_h)
    nmda_pct = 100.0 * (pk_h - max(v_h_ap5)) / pk_h
    assert 1.00 <= pk_h <= 1.25
    assert 20.0 <= nmda_pct <= 27.0

    plan = get_synapse_profile("human_l23_planert_fastap_like")
    v_p1 = run_epsp(plan, [5.0], nmda=True)
    v_p2 = run_epsp(plan, [5.0, 55.0], nmda=True)
    diff = [v_p2[i] - v_p1[i] for i in range(len(v_p1))]
    ppr50 = max(diff[int(round(55.0 / dt)):]) / max(v_p1)
    assert 0.31 <= max(v_p1) <= 1.14
    assert 1.05 <= ppr50 <= 1.33
