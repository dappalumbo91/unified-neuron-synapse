"""Regression and contract tests for learned-routing AMPA conductance normalization.

Contract:
    For an all_dendrites (routing_mode="learned") route with K target
    dendrites, the 55.0 nS total AMPA conductance budget is normalized exactly
    once by K, yielding 55.0 / K nS per edge (55.0 at K=1, 27.5 at K=2,
    13.75 at K=4) and 55.0 nS summed across the K target dendrites for each
    (input_channel, output_neuron) pair.
"""
from __future__ import annotations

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


@pytest.mark.parametrize("k_dend", [1, 2, 4])
def test_learned_routing_single_normalization_per_edge_and_route_total(k_dend: int) -> None:
    torch.set_num_threads(1)
    expected_edge = 55.0 / float(k_dend)
    cfg = Phase5Config(
        name=f"ampa_norm_k{k_dend}",
        routing_mode="learned",
        num_dendrites=k_dend,
        synapse_profile="default",
        nmda_enabled=False,
        fan_in_per_channel=1,
        synapse_overrides=None,
        precision_mode="cpu_float64",
    )
    snet = Phase5TransferNetwork(cfg, model_init_seed=101)
    bnet = BatchedPhase5TransferNetwork(cfg, [101])

    syns = snet.core.net.synapses
    edges = snet.core.net.edges
    assert len(syns) == len(edges)
    for syn in syns:
        assert float(syn.cfg.g_bar_nS) == pytest.approx(expected_edge, abs=1e-12)
        assert float(syn.cfg.g_bar_nmda_nS) == 0.0

    assert float(bnet.syn_cfg.g_bar_nS) == pytest.approx(expected_edge, abs=1e-12)
    assert float(bnet.syn_cfg.g_bar_nmda_nS) == 0.0

    # Regression guard against double division (55.0 / K^2)
    if k_dend > 1:
        assert abs(float(bnet.syn_cfg.g_bar_nS) - (55.0 / float(k_dend * k_dend))) > 1.0

    # Total conductance across the K target dendrites per (pre_id, post_id) route equals 55.0 nS
    route_totals: dict[tuple[int, int], float] = {}
    route_counts: dict[tuple[int, int], int] = {}
    for edge, syn in zip(edges, syns):
        key = (int(edge.pre_id), int(edge.post_id))
        route_totals[key] = route_totals.get(key, 0.0) + float(syn.cfg.g_bar_nS)
        route_counts[key] = route_counts.get(key, 0) + 1
    assert len(route_totals) > 0
    for key, total_g in route_totals.items():
        assert route_counts[key] == k_dend
        assert total_g == pytest.approx(55.0, abs=1e-12)


@pytest.mark.parametrize("k_dend", [1, 2, 4])
def test_default_synapse_matches_explicit_equivalent_config(k_dend: int) -> None:
    torch.set_num_threads(1)
    sb = SeedBundle.from_sweep_seed(2841)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)

    cfg_default = Phase5Config(
        name=f"default_k{k_dend}",
        routing_mode="learned",
        num_dendrites=k_dend,
        synapse_profile="default",
        nmda_enabled=False,
        fan_in_per_channel=1,
        synapse_overrides=None,
        precision_mode="cpu_float64",
    )
    cfg_explicit = Phase5Config(
        name=f"explicit_k{k_dend}",
        routing_mode="learned",
        num_dendrites=k_dend,
        synapse_profile="default",
        nmda_enabled=False,
        fan_in_per_channel=1,
        synapse_overrides={"g_bar_ampa_nS": 55.0},
        precision_mode="cpu_float64",
    )

    s_def = Phase5TransferNetwork(cfg_default, sb.model_init_seed)
    s_exp = Phase5TransferNetwork(cfg_explicit, sb.model_init_seed)
    b_def = BatchedPhase5TransferNetwork(cfg_default, [sb.model_init_seed])
    b_exp = BatchedPhase5TransferNetwork(cfg_explicit, [sb.model_init_seed])

    assert float(b_def.syn_cfg.g_bar_nS) == float(b_exp.syn_cfg.g_bar_nS) == pytest.approx(55.0 / k_dend, abs=1e-12)
    for syn_d, syn_e in zip(s_def.core.net.synapses, s_exp.core.net.synapses):
        assert syn_d.cfg == syn_e.cfg

    for i in range(3):
        ex = ds["train_a"][i]
        od = b_def.run_trial_batch([ex], learn=True)[0]
        oe = b_exp.run_trial_batch([ex], learn=True)[0]
        assert int(od["pred"]) == int(oe["pred"])
    assert np.array_equal(b_def.w.cpu().numpy(), b_exp.w.cpu().numpy())


@pytest.mark.parametrize(
    ("routing_mode", "k_dend"),
    [
        ("fixed_modulo", 2),
        ("fixed_one_per_dendrite", 4),
        ("randomized", 4),
    ],
)
def test_non_learned_routing_conductance_unchanged(routing_mode: str, k_dend: int) -> None:
    torch.set_num_threads(1)
    cfg = Phase5Config(
        name=f"non_learned_{routing_mode}",
        routing_mode=routing_mode,
        num_dendrites=k_dend,
        synapse_profile="default",
        nmda_enabled=False,
        fan_in_per_channel=1,
        precision_mode="cpu_float64",
    )
    snet = Phase5TransferNetwork(cfg, model_init_seed=101)
    bnet = BatchedPhase5TransferNetwork(cfg, [101])
    assert float(bnet.syn_cfg.g_bar_nS) == pytest.approx(55.0, abs=1e-12)
    for syn in snet.core.net.synapses:
        assert float(syn.cfg.g_bar_nS) == pytest.approx(55.0, abs=1e-12)


@pytest.mark.parametrize("ais_mode", ["adex", "minimal_na"])
def test_learned_routing_default_synapse_scalar_vs_batched_parity(ais_mode: str) -> None:
    torch.set_num_threads(1)
    sb = SeedBundle.from_sweep_seed(2841)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)
    cfg = Phase5Config(
        name=f"parity_{ais_mode}",
        routing_mode="learned",
        num_dendrites=4,
        ais_mode=ais_mode,
        nmda_enabled=False,
        synapse_profile="default",
        fan_in_per_channel=1,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        precision_mode="cpu_float64",
    )
    snet = Phase5TransferNetwork(cfg, sb.model_init_seed)
    bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    assert float(bnet.syn_cfg.g_bar_nS) == pytest.approx(13.75, abs=1e-12)
    for i in range(3):
        ex = ds["train_a"][i]
        so = snet.run_trial(ex, learn=True)
        bo = bnet.run_trial_batch([ex], learn=True)[0]
        assert int(so["pred"]) == int(bo["pred"])
    s_w = np.asarray([float(s.w) for s in snet.core.net.synapses], dtype=np.float64)
    b_w = bnet.w.cpu().numpy()[0]
    assert np.allclose(s_w, b_w, atol=1e-12)
