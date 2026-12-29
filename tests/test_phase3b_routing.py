"""Unit tests for v0.8.0 Phase 3B routing and branch-aware readout extensions."""
from __future__ import annotations

import numpy as np
import pytest

from unified_neuron_synapse import (
    ConsolidationHookConfig,
    IntegratedLearningNetwork,
    IntegratedNetworkConfig,
)
from unified_neuron_synapse.network.integrated_core import ModularReadoutHead, ReadoutHeadConfig


def test_default_cap7_backwards_compatibility() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(seed=101, num_columns=2)
    assert cfg.routing[0].dendrite_routing == "modulo"
    assert cfg.readouts[0].mode == "spike_count"
    net = IntegratedLearningNetwork(cfg)
    acc = net.accounting()
    assert acc.directed_edges == 16
    assert acc.plastic_edges == 16
    assert acc.readout_parameters == 0
    # Verify exact modulo assignment (0,2 -> dend_0; 1,3 -> dend_1)
    for e in net.net.edges:
        expected = "dend_0" if e.pre_id % 2 == 0 else "dend_1"
        assert e.target_compartment == expected


def test_one_per_dendrite_routing_and_area_conservation() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        num_columns=2,
        num_dendrites=4,
        dendrite_routing="one_per_dendrite",
        conserve_dendritic_area=True,
    )
    # JSON round-trip preserves new fields
    rt = IntegratedNetworkConfig.from_json(cfg.to_json())
    assert rt == cfg
    assert rt.layers[0].unit.c_dend_pF == pytest.approx(17.5)
    assert rt.layers[0].unit.g_leak_dend_nS == pytest.approx(1.0)
    assert rt.layers[0].unit.g_axial_dend_soma_nS == pytest.approx(6.0)

    net = IntegratedLearningNetwork(rt)
    acc = net.accounting()
    assert acc.directed_edges == 16
    assert acc.plastic_edges == 16
    assert acc.readout_parameters == 0
    # 4 inputs (1 comp each) + 4 column units (6 comps each: 4 dend + soma + ais) = 28
    assert acc.total_compartments == 28
    for e in net.net.edges:
        assert e.target_compartment == f"dend_{e.pre_id}"


def test_all_dendrites_fanout_accounting_and_conductance_scaling() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        num_columns=2,
        num_dendrites=2,
        dendrite_routing="all_dendrites",
    )
    net = IntegratedLearningNetwork(cfg)
    acc = net.accounting()
    assert acc.directed_edges == 32
    assert acc.plastic_edges == 32
    assert acc.readout_parameters == 0
    for syn in net.net.synapses:
        assert syn.cfg.g_bar_nS == pytest.approx(27.5)


def test_branch_aware_readout_tie_break_and_zero_params() -> None:
    head = ModularReadoutHead(
        ReadoutHeadConfig(
            name="ba",
            mode="branch_aware_spike_count",
            source_layer=0,
            source_columns=(0,),
            num_outputs=2,
            tie_break_membrane=True,
            branch_weight=0.5,
        ),
        source_neuron_ids=(4, 5),
    )
    assert head.num_parameters == 0
    # Spike tie, soma slightly favors unit 0 (-30 vs -31), but dendrite peak strongly favors unit 1 (-10 vs -25)
    out = head.evaluate(
        spike_counts=np.array([1.0, 1.0]),
        membrane_peaks_mV=np.array([-30.0, -31.0]),
        duration_ms=40.0,
        dendrite_peaks_mV=[np.array([-25.0, -65.0]), np.array([-10.0, -65.0])],
    )
    assert out.pred == 1
    # When spikes differ, spike count still wins
    out2 = head.evaluate(
        spike_counts=np.array([2.0, 1.0]),
        membrane_peaks_mV=np.array([-30.0, -31.0]),
        duration_ms=40.0,
        dendrite_peaks_mV=[np.array([-25.0, -65.0]), np.array([-10.0, -65.0])],
    )
    assert out2.pred == 0


def test_branch_aware_readout_end_to_end_float64() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        num_columns=2,
        readout_mode="branch_aware_spike_count",
        consolidation=ConsolidationHookConfig(enabled=True, context_gated_subpopulations=True, inactive_plasticity_gain=0.0),
        precision_policy="cpu_float64",
    )
    net = IntegratedLearningNetwork(cfg)
    assert net.precision_policy.mode == "cpu_float64"
    sp = np.zeros((80, 4), dtype=np.float32)
    sp[10, 0] = 1.0
    sp[20, 2] = 1.0
    res = net.run_trial(sp, target_y=0, learn=True, context_id="task_1")
    assert res.pred in (0, 1)
    assert res.readout.mode == "branch_aware_spike_count"
