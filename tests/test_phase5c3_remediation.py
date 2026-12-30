"""Regression and CPU-vs-batched parity tests for Phase 5C.3 WP-A & WP-B opt-in refinements."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1


def test_wpa_kinetic_dcaap_breaks_static_latch() -> None:
    """Static gidon_dcaap remains unchanged (latches); opt-in m_kinetics repolarizes cleanly."""
    base_kw = dict(
        num_dendrites=4,
        c_dend_pF=17.5,
        g_leak_dend_nS=1.0,
        g_axial_dend_soma_nS=6.0,
        e_leak_mV=-71.0,
        dendritic_mode="gidon_dcaap",
    )
    scfg = SolverConfig(dt_ms=0.2)

    def run_end_v(extra: dict) -> float:
        n = UnifiedNeuronV1(NeuronConfig(**base_kw, **extra), scfg, batch_size=1)
        n.reset_state()
        ga = torch.zeros((1, 6), dtype=torch.float64)
        gn = torch.zeros_like(ga)
        gg = torch.zeros_like(ga)
        for i in range(400):
            t = i * 0.2
            ga[0, 0] = 8.0 if 10.0 <= t < 15.0 else 0.0
            n.step(g_ampa_nS=ga, g_nmda_nS=gn, g_gaba_a_nS=gg)
        return float(n.v[0, 0])

    v_static = run_end_v({})
    v_m = run_end_v({"dcaap_use_m_kinetics": True, "dcaap_tau_m_ms": 2.0})
    v_h = run_end_v({"dcaap_use_h_inactivation": True, "dcaap_tau_h_inact_ms": 15.0})
    assert v_static > -50.0, f"Static reference should preserve latching behavior, got {v_static}"
    assert v_m < -65.0, f"m_kinetics should repolarize cleanly, got {v_m}"
    assert v_h < -65.0, f"h_inactivation should repolarize cleanly, got {v_h}"


@pytest.mark.parametrize(
    "kin_kw",
    [
        {},
        {"dcaap_use_m_kinetics": True, "dcaap_tau_m_ms": 2.0},
        {"dcaap_use_h_inactivation": True, "dcaap_tau_h_inact_ms": 15.0},
        {"dcaap_use_repol_current": True, "dcaap_g_repol_nS": 1.0},
        {"dcaap_use_refractory": True, "dcaap_tau_ref_ms": 20.0},
        {
            "dcaap_use_m_kinetics": True,
            "dcaap_use_h_inactivation": True,
            "dcaap_use_repol_current": True,
            "dcaap_use_refractory": True,
        },
    ],
)
def test_wpa_kinetic_dcaap_scalar_batched_parity(kin_kw: dict) -> None:
    sb = SeedBundle.from_sweep_seed(811)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)
    cfg = Phase5Config(
        name="parity_wpa",
        dendritic_mode="gidon_dcaap",
        routing_mode="learned",
        routing_grad_mode="combined",
        temporal_feature_mode="two_window_dend",
        lr_readout=0.02,
        readout_center=True,
        readout_scale=True,
        precision_mode="cpu_float64",
        **kin_kw,
    )
    sn = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bn = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    for ex in ds["train_a"][:3]:
        sn.run_trial(ex, learn=True)
        bn.run_trial_batch([ex], learn=True)
    assert float(np.max(np.abs(sn.ro_W - bn.ro_W[0]))) < 1e-11
    ev_s = float(np.mean([sn.run_trial(ex, learn=False)["correct"] for ex in ds["test_a"][:4]]))
    ev_b = bn.evaluate_trials_batch([ds["test_a"][:4]])[0]["acc"]
    assert abs(ev_s - ev_b) < 1e-12


@pytest.mark.parametrize(
    "wpb_kw",
    [
        {},
        {"weight_tag_quantile_floor": 0.5, "weight_tag_sharpen_power": 2.0},
        {"weight_ctx_full_plasticity": True, "weight_fast_clip": 1.0},
        {"weight_cons_delay_trials": 6},
        {
            "weight_tag_quantile_floor": 0.5,
            "weight_tag_sharpen_power": 2.0,
            "weight_ctx_full_plasticity": True,
            "weight_fast_clip": 1.0,
            "weight_cons_delay_trials": 6,
        },
    ],
)
def test_wpb_consolidation_scalar_batched_parity(wpb_kw: dict) -> None:
    sb = SeedBundle.from_sweep_seed(801)
    ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb)
    cfg = Phase5Config(
        name="parity_wpb",
        dendritic_mode="gidon_dcaap",
        routing_mode="learned",
        routing_grad_mode="combined",
        routing_context_gating=True,
        routing_consolidation_mode="stc_tag_capture",
        weight_consolidation_mode="stc_ctx_fast_slow",
        weight_cons_lambda=0.1,
        weight_cons_damp=0.8,
        context_signature_mode="pair_focused",
        context_infer_temp=0.05,
        temporal_feature_mode="two_window_dend",
        lr_readout=0.02,
        readout_center=True,
        readout_scale=True,
        precision_mode="cpu_float64",
        **wpb_kw,
    )
    sn = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bn = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    for ex in ds["train_a"][:4]:
        sn.run_trial(ex, learn=True)
        bn.run_trial_batch([ex], learn=True)
    sn.consolidate_routing()
    sn.consolidate_weights()
    bn.consolidate_routing()
    bn.consolidate_weights()
    for ex in ds["train_b"][:4]:
        sn.run_trial(ex, learn=True)
        bn.run_trial_batch([ex], learn=True)
    assert float(np.max(np.abs(sn.w_slow - bn.w_slow[0]))) < 1e-12
    assert float(np.max(np.abs(sn.w_ctx - bn.w_ctx[0]))) < 1e-12
    assert float(np.max(np.abs(sn.ro_W - bn.ro_W[0]))) < 1e-11

