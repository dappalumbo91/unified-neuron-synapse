import numpy as np
import pytest
import torch

from unified_neuron_synapse import NeuronConfig, SolverConfig, UnifiedNeuronV1, nmda_mg_block, solve_neuron_reference


def test_rest_stability_and_axial_conservation():
    cfg = NeuronConfig(num_dendrites=2)
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    for _ in range(200):
        out = n.step(adex_enabled=False)
    assert torch.allclose(out.v_mV, torch.full_like(out.v_mV, cfg.e_leak_mV), atol=1e-12)
    # Perturb dend_0 and verify axial currents sum to 0 identically
    n.v[:, 0] = -40.0
    iax = n.axial_currents_pA()
    assert abs(float(iax.sum().item())) < 1e-12


def test_ais_only_reset_soma_not_reset():
    cfg = NeuronConfig(num_dendrites=2)
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    i_ext = torch.zeros((1, 4), dtype=torch.float64)
    i_ext[:, 2] = 600.0  # strong somatic drive
    spiked_step = False
    for _ in range(500):
        out = n.step(i_ext_pA=i_ext, adex_enabled=True)
        if bool(out.spikes[0]):
            spiked_step = True
            # AIS is reset to v_reset, while soma is NOT reset to v_reset
            assert abs(float(out.v_mV[0, 3]) - cfg.v_reset_ais_mV) < 1e-9
            assert float(out.v_mV[0, 2]) > cfg.v_reset_ais_mV + 2.0
            assert not np.isnan(float(out.spike_times_ms[0]))
            break
    assert spiked_step, "Neuron failed to fire under 600 pA somatic step"


def test_graded_output_reserved_v11():
    n = UnifiedNeuronV1(NeuronConfig(num_dendrites=2))
    with pytest.raises(NotImplementedError):
        n.graded_output()


def test_dendritic_modes_and_reference_solver():
    for mode in ("linear", "gidon_dcaap", "gooch_na"):
        n = UnifiedNeuronV1(NeuronConfig(num_dendrites=2, dendritic_mode=mode))
        i_ext = torch.zeros((1, 4), dtype=torch.float64)
        i_ext[:, 0] = 300.0
        for _ in range(100):
            out = n.step(i_ext_pA=i_ext, adex_enabled=False)
        assert torch.all(torch.isfinite(out.v_mV))

    # Compare passive step against SciPy DOP853
    cfg = NeuronConfig(num_dendrites=2)
    t_eval = np.linspace(0.0, 20.0, 201)
    i_vec = np.array([150.0, 0.0, 0.0, 0.0])
    v_ref, _ = solve_neuron_reference(cfg, (0.0, 20.0), t_eval, lambda t: i_vec, adex_enabled=False, method="DOP853")
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    i_t = torch.tensor(i_vec, dtype=torch.float64).unsqueeze(0)
    for _ in range(200):
        out = n.step(i_ext_pA=i_t, adex_enabled=False)
    err = np.max(np.abs(out.v_mV[0].numpy() - v_ref[-1]))
    assert err < 0.05, f"Passive error vs DOP853 too large: {err}"
