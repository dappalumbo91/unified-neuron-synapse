import math
import torch

from unified_neuron_synapse import DynamicSynapseV1, PlasticityConfig, SolverConfig, SynapseConfig, ThreeFactorSTDP


def test_release_time_weight_capture():
    cfg = SynapseConfig(receptor="AMPA", g_bar_nS=2.0, delay_ms=2.0, u_baseline=0.5, facilitation_enabled=False, tau_decay_ms=5.0, w_init=1.0)
    syn = DynamicSynapseV1(cfg, SolverConfig(dt_ms=0.1))
    # Fire at t=0.1 ms with w=1.0
    g = syn.step(pre_spikes=torch.tensor([True]))
    assert float(g[0]) == 0.0  # not arrived yet
    # Mutate weight to 3.0 while event is in transit!
    syn.set_weights(torch.tensor([3.0], dtype=torch.float64))
    # Step until arrival at t = 2.1 ms (20 more steps of 0.1 ms)
    for _ in range(20):
        g = syn.step()
    # Expected conductance uses captured w=1.0: g_bar * w_cap * q = 2.0 * 1.0 * 0.5 = 1.0 nS
    assert abs(float(g[0]) - 1.0) < 1e-9, f"Expected captured w=1.0 -> 1.0 nS, got {float(g[0])}"


def test_stdp_ordering_and_stp_independence():
    scfg = SynapseConfig(u_baseline=0.4, tau_d_ms=100.0, tau_f_ms=50.0, w_init=1.0)
    syn = DynamicSynapseV1(scfg, SolverConfig(dt_ms=0.1))
    pcfg = PlasticityConfig(enabled=True, a_plus=0.1, a_minus=0.05, eta=1.0, w_min=0.0, w_max=2.0)
    stdp = ThreeFactorSTDP(pcfg)

    u_before, x_before = syn.u.clone(), syn.x.clone()
    # Pre spike at t=0, then post spike 5 ms later -> causal LTP (e > 0)
    stdp.on_pre_spikes(torch.tensor([True]))
    assert float(stdp.e[0]) == 0.0  # r was 0 before pre spike
    assert float(stdp.p[0]) == 1.0
    stdp.step_decay(5.0)
    stdp.on_post_spikes(torch.tensor([True]))
    expected_e = 0.1 * math.exp(-5.0 / pcfg.tau_pre_ms)
    assert abs(float(stdp.e[0]) - expected_e) < 1e-12

    new_w = stdp.apply_modulator(syn.w, delta=+1.0)
    syn.set_weights(new_w)
    assert float(syn.w[0]) > 1.0
    # STP (u, x) must remain completely untouched
    assert torch.equal(syn.u, u_before)
    assert torch.equal(syn.x, x_before)
