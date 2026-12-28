"""Unit tests for v0.7.1 remediation mechanics (step_fast Schur solver & STDP deadlock guards)."""
from __future__ import annotations

import torch

from unified_neuron_synapse.config import NeuronConfig, PlasticityConfig, SolverConfig
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from unified_neuron_synapse.plasticity.three_factor_stdp import ThreeFactorSTDP


def test_step_fast_matches_reference_step_subthreshold_float64() -> None:
    """Subthreshold multi-step Schur-complement step_fast() matches step() to < 1e-12 mV when substeps match."""
    cfg = NeuronConfig(num_dendrites=2)
    solver = SolverConfig(dt_ms=0.1, adex_substeps=1)
    n_ref = UnifiedNeuronV1(config=cfg, solver=solver, batch_size=8)
    n_fast = UnifiedNeuronV1(config=cfg, solver=solver, batch_size=8)

    gen = torch.Generator().manual_seed(701)
    for _ in range(30):
        g_ampa = torch.rand((8, 4), generator=gen, dtype=torch.float64) * 0.4
        g_gaba = torch.rand((8, 4), generator=gen, dtype=torch.float64) * 0.2
        out_ref = n_ref.step(g_ampa_nS=g_ampa, g_gaba_a_nS=g_gaba)
        out_fast = n_fast.step_fast(g_ampa_nS=g_ampa, g_gaba_a_nS=g_gaba, fixed_substeps=1)
        assert torch.equal(out_ref.spikes, out_fast.spikes)
        assert (out_ref.v_mV - out_fast.v_mV).abs().max().item() < 1e-12
        assert (out_ref.w_ais_pA - out_fast.w_ais_pA).abs().max().item() < 1e-12


def test_step_fast_matches_reference_step_spiking_float64() -> None:
    """Spiking 100-step Schur-complement step_fast() produces 0 spike mismatches and < 1e-8 mV max diff."""
    cfg = NeuronConfig(num_dendrites=2)
    solver = SolverConfig(dt_ms=0.1, adex_substeps=1)
    n_ref = UnifiedNeuronV1(config=cfg, solver=solver, batch_size=16)
    n_fast = UnifiedNeuronV1(config=cfg, solver=solver, batch_size=16)

    gen = torch.Generator().manual_seed(702)
    max_dv = 0.0
    total_spikes = 0
    for _ in range(100):
        i_ext = torch.zeros((16, 4), dtype=torch.float64)
        i_ext[:, 0] = 900.0 + 200.0 * torch.rand((16,), generator=gen, dtype=torch.float64)
        g_ampa = torch.rand((16, 4), generator=gen, dtype=torch.float64) * 5.0
        out_ref = n_ref.step(i_ext_pA=i_ext, g_ampa_nS=g_ampa)
        out_fast = n_fast.step_fast(i_ext_pA=i_ext, g_ampa_nS=g_ampa, fixed_substeps=1)
        assert torch.equal(out_ref.spikes, out_fast.spikes)
        total_spikes += int(out_ref.spikes.sum().item())
        max_dv = max(max_dv, float((out_ref.v_mV - out_fast.v_mV).abs().max().item()))

    assert total_spikes > 0
    assert max_dv < 1e-8


def test_stdp_deadlock_guards_e_clip_and_subthreshold_eligibility() -> None:
    """Verify opt-in e_clip bounds single-trial |dw| and subthreshold_e rescues e==0 only when delta > 0."""
    cfg = PlasticityConfig(enabled=True, eta=0.1, w_min=0.0, w_max=5.0, e_clip=0.8)
    stdp = ThreeFactorSTDP(config=cfg, num_synapses=4, dtype=torch.float64)
    stdp.e = torch.tensor([5.0, 0.0, -5.0, 0.0], dtype=torch.float64)
    w0 = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    sub_e = torch.tensor([0.5, 0.4, 0.5, 0.4], dtype=torch.float64)

    w_pos = stdp.apply_modulator(w0, delta=1.0, subthreshold_e=sub_e)
    assert abs(float(w_pos[0] - 1.08)) < 1e-12
    assert abs(float(w_pos[1] - 0.04)) < 1e-12
    assert abs(float(w_pos[2] - 0.92)) < 1e-12
    assert abs(float(w_pos[3] - 0.04)) < 1e-12

    w_neg = stdp.apply_modulator(w0, delta=-1.0, subthreshold_e=sub_e)
    assert abs(float(w_neg[1] - 0.0)) < 1e-12
    assert abs(float(w_neg[3] - 0.0)) < 1e-12
    assert abs(float(w_neg[0] - 0.92)) < 1e-12
