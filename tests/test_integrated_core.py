"""v0.8.0 Phase 2 unit & integration tests for the Integrated Learning Architecture."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from unified_neuron_synapse import (
    AdaptationMechanismConfig,
    ConsolidationHook,
    CoordinationMechanismConfig,
    DEFAULT_PRECISION_MODE,
    IntegratedLearningNetwork,
    IntegratedNetworkConfig,
    LayerConfig,
    PlasticityMechanismConfig,
    PrecisionPolicyError,
    ReadoutHeadConfig,
    RoutingConnectionConfig,
    SolverConfig,
    UnitMechanismConfig,
)


def _sample_spikes(T: int = 40, n_in: int = 2, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sp = np.zeros((T, n_in), dtype=np.float64)
    for ch in range(n_in):
        idx = rng.choice(np.arange(2, T - 4), size=4, replace=False)
        sp[idx, ch] = 1.0
    return sp


# ---------------------------------------------------------------------------
# 1. Config validation & JSON serialization round-trip
# ---------------------------------------------------------------------------


def test_config_json_roundtrip_default_and_presets() -> None:
    configs = [
        IntegratedNetworkConfig(),
        IntegratedNetworkConfig.for_cap3(seed=101, op4a_enabled=True, op4b_enabled=True),
        IntegratedNetworkConfig.for_cap4(seed=102, stp_enabled=True, adex_enabled=True),
        IntegratedNetworkConfig.for_cap5(seed=103, a5_enabled=True),
    ]
    for cfg in configs:
        raw = cfg.to_json()
        reloaded = IntegratedNetworkConfig.from_json(raw)
        assert reloaded == cfg


def test_config_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        IntegratedNetworkConfig(num_inputs=0)
    with pytest.raises(ValueError):
        IntegratedNetworkConfig(layers=())
    with pytest.raises(ValueError):
        IntegratedNetworkConfig(readouts=())
    with pytest.raises(ValueError):
        IntegratedNetworkConfig(precision_policy="not_a_mode")
    with pytest.raises(ValueError):
        IntegratedNetworkConfig(
            readouts=(
                ReadoutHeadConfig(name="dup", source_layer=0, source_columns=(0,)),
                ReadoutHeadConfig(name="dup", source_layer=0, source_columns=(0,)),
            )
        )
    with pytest.raises(ValueError):
        IntegratedNetworkConfig(
            routing=(RoutingConnectionConfig(src_layer=5, src_column=0, dst_layer=0, dst_column=0),)
        )
    with pytest.raises(ValueError):
        UnitMechanismConfig(compartmental=True, num_dendrites=3)


# ---------------------------------------------------------------------------
# 2. Independent mechanism switches (K2 vs point, A5, STP, AdEx, OP4a, OP4b)
# ---------------------------------------------------------------------------


def test_k2_compartmental_vs_point_p0_switch() -> None:
    net_k2 = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(compartmental=True))
    net_p0 = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(compartmental=False))

    acc_k2 = net_k2.accounting()
    acc_p0 = net_p0.accounting()
    assert acc_k2.mechanisms["k2_compartmental"] is True
    assert acc_p0.mechanisms["k2_compartmental"] is False
    # 2 input point neurons (2 comp) + 2 K2 units (2*4=8 comp) = 10 vs 2+2 = 4
    assert acc_k2.total_compartments == 10
    assert acc_p0.total_compartments == 4
    assert all(e.target_compartment == "soma" for e in net_p0.net.edges)

    sp = _sample_spikes(T=40, n_in=2)
    r_k2 = net_k2.run_trial(sp, target_y=0, learn=True)
    r_p0 = net_p0.run_trial(sp, target_y=0, learn=True)
    assert r_k2.pred in (0, 1)
    assert r_p0.pred in (0, 1)


def test_a5_plasticity_switch_on_and_off() -> None:
    sp = _sample_spikes(T=50, n_in=2, seed=11)

    net_on = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(a5_enabled=True))
    w_before_on = [float(s.w.item()) for s in net_on.net.synapses]
    res_on = net_on.run_trial(sp, target_y=0, learn=True)
    w_after_on = [float(s.w.item()) for s in net_on.net.synapses]
    assert net_on.accounting().plastic_edges == 8
    assert res_on.max_abs_dw > 0.0
    assert w_after_on != w_before_on

    net_off = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(a5_enabled=False))
    w_before_off = [float(s.w.item()) for s in net_off.net.synapses]
    res_off = net_off.run_trial(sp, target_y=0, learn=True)
    w_after_off = [float(s.w.item()) for s in net_off.net.synapses]
    assert net_off.accounting().plastic_edges == 0
    assert res_off.max_abs_dw == 0.0
    assert w_after_off == w_before_off


def test_stp_and_adex_independent_switches() -> None:
    net_both = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(stp_enabled=True, adex_enabled=True))
    net_stp_only = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(stp_enabled=True, adex_enabled=False))
    net_adex_only = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(stp_enabled=False, adex_enabled=True))
    net_neither = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(stp_enabled=False, adex_enabled=False))

    assert net_both.net.synapses[0].cfg.u_baseline == pytest.approx(0.35)
    assert net_both.net.neurons[2].cfg.b_ais_pA == pytest.approx(20.0)

    assert net_stp_only.net.synapses[0].cfg.u_baseline == pytest.approx(0.35)
    assert net_stp_only.net.neurons[2].cfg.b_ais_pA == pytest.approx(0.0)
    assert net_stp_only.net.neurons[2].cfg.a_ais_nS == pytest.approx(0.0)

    assert net_adex_only.net.synapses[0].cfg.u_baseline == pytest.approx(1.0)
    assert net_adex_only.net.synapses[0].cfg.facilitation_enabled is False
    assert net_adex_only.net.neurons[2].cfg.b_ais_pA == pytest.approx(20.0)

    assert net_neither.net.synapses[0].cfg.u_baseline == pytest.approx(1.0)
    assert net_neither.net.neurons[2].cfg.b_ais_pA == pytest.approx(0.0)


def test_op4a_and_op4b_coordination_switches() -> None:
    net_off = IntegratedLearningNetwork(
        IntegratedNetworkConfig.for_cap3(op4a_enabled=False, op4b_enabled=False)
    )
    net_op4b = IntegratedLearningNetwork(
        IntegratedNetworkConfig.for_cap3(op4a_enabled=True, op4b_enabled=True)
    )

    acc_off = net_off.accounting()
    acc_on = net_op4b.accounting()
    assert acc_off.num_coordination_neurons == 0
    assert acc_off.coordination_edges == 0
    # 1 column -> 1 VIP + 1 SST = 2 coordination neurons; 1 VIP->SST + 2 SST->Pyr = 3 edges
    assert acc_on.num_coordination_neurons == 2
    assert acc_on.coordination_edges == 3
    assert sum(1 for e in net_op4b.net.edges if e.is_sst_output) == 2

    # OP4a channel updates work when enabled, no-op when disabled
    net_op4b.set_modulation(ach_nicotinic=1.2, mglur_group1=0.8)
    assert net_op4b.net.mod.ach_nicotinic == pytest.approx(1.2)
    assert net_op4b.net.mod.mglur_group1 == pytest.approx(0.8)

    net_off.set_modulation(ach_nicotinic=1.2, mglur_group1=0.8)
    assert net_off.net.mod.ach_nicotinic == pytest.approx(0.0)
    assert net_off.net.mod.mglur_group1 == pytest.approx(0.0)

    # VIP drive runs cleanly through OP4b
    sp = _sample_spikes(T=30, n_in=2)
    res = net_op4b.run_trial(sp, vip_drive_by_column={(0, 0): 400.0})
    assert res.pred in (0, 1)


# ---------------------------------------------------------------------------
# 3. Multi-layer, multi-column, routing & modular readouts + determinism
# ---------------------------------------------------------------------------


def test_multilayer_multicolumn_routing_and_modular_readouts() -> None:
    cfg = IntegratedNetworkConfig(
        num_inputs=4,
        layers=(
            LayerConfig(num_columns=2, units_per_column=2),
            LayerConfig(num_columns=2, units_per_column=2),
        ),
        routing=(
            RoutingConnectionConfig(src_layer=-1, src_column=0, dst_layer=0, dst_column=0, pattern="all_to_all", delays_ms=(1.0,)),
            RoutingConnectionConfig(src_layer=-1, src_column=0, dst_layer=0, dst_column=1, pattern="all_to_all", delays_ms=(1.0,)),
            RoutingConnectionConfig(src_layer=0, src_column=0, dst_layer=1, dst_column=0, pattern="feed_forward", delays_ms=(1.0,)),
            RoutingConnectionConfig(src_layer=0, src_column=1, dst_layer=1, dst_column=1, pattern="one_to_one", delays_ms=(1.0,)),
            RoutingConnectionConfig(src_layer=0, src_column=0, dst_layer=0, dst_column=1, pattern="lateral", delays_ms=(1.5,)),
            RoutingConnectionConfig(src_layer=1, src_column=0, dst_layer=1, dst_column=0, pattern="recurrent", delays_ms=(2.0,)),
            RoutingConnectionConfig(src_layer=-1, src_column=0, dst_layer=1, dst_column=0, pattern="skip", delays_ms=(1.0,), plastic=False),
        ),
        coordination=CoordinationMechanismConfig(op4a_enabled=True, op4b_enabled=True),
        readouts=(
            ReadoutHeadConfig(name="counts_c0", mode="spike_count", source_layer=1, source_columns=(0,), num_outputs=2),
            ReadoutHeadConfig(name="rate_c1", mode="rate", source_layer=1, source_columns=(1,), num_outputs=2),
            ReadoutHeadConfig(name="vpeak_c0", mode="membrane_peak", source_layer=1, source_columns=(0,), num_outputs=2),
            ReadoutHeadConfig(name="proj_all", mode="linear_projection", source_layer=1, source_columns=(0, 1), num_outputs=3),
        ),
        seed=202,
    )
    net1 = IntegratedLearningNetwork(cfg)
    net2 = IntegratedLearningNetwork(cfg)

    sp = _sample_spikes(T=30, n_in=4, seed=99)
    r1 = net1.run_trial(sp, readout_name="proj_all", target_y=1, learn=True)
    r2 = net2.run_trial(sp, readout_name="proj_all", target_y=1, learn=True)

    # Determinism across identical seeds
    assert r1.pred == r2.pred
    assert r1.spike_counts_all == r2.spike_counts_all
    assert np.allclose(r1.all_readouts["proj_all"].scores, r2.all_readouts["proj_all"].scores)

    # Shapes of all modular readouts
    assert r1.all_readouts["counts_c0"].scores.shape == (2,)
    assert r1.all_readouts["rate_c1"].scores.shape == (2,)
    assert r1.all_readouts["vpeak_c0"].scores.shape == (2,)
    assert r1.all_readouts["proj_all"].scores.shape == (3,)
    assert 0 <= r1.all_readouts["proj_all"].pred < 3

    # Explicit accounting check:
    # Routed edges:
    #   (-1,0)->(0,0): 4*2=8 (plastic)
    #   (-1,0)->(0,1): 4*2=8 (plastic)
    #   (0,0)->(1,0):  2*2=4 (plastic)
    #   (0,1)->(1,1):  one_to_one -> 2 (plastic)
    #   (0,0)->(0,1):  lateral -> 2*2=4 (plastic)
    #   (1,0)->(1,0):  recurrent -> 2*2=4 (plastic)
    #   (-1,0)->(1,0): skip -> 4*2=8 (non-plastic)
    #   Routed total = 38 (30 plastic)
    # OP4b coordination: 4 columns -> 8 neurons (4 VIP + 4 SST), edges = 4*(1 + 2) = 12
    # Readout params: linear_projection (in_dim=4, out=3) -> 4*3 + 3 = 15
    acc = net1.accounting()
    assert acc.num_input_neurons == 4
    assert acc.num_column_neurons == 8
    assert acc.num_coordination_neurons == 8
    assert acc.total_neurons == 20
    assert acc.coordination_edges == 12
    assert acc.directed_edges == 38 + 12
    assert acc.plastic_edges == 30
    assert acc.readout_parameters == 15
    assert acc.trainable_parameters == 30 + 15
    assert acc.total_parameters == 50 + 15


# ---------------------------------------------------------------------------
# 4. PrecisionPolicy integration
# ---------------------------------------------------------------------------


def test_precision_policy_default_and_float32_learning_rejection() -> None:
    net_default = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3())
    assert net_default.precision_policy.mode == DEFAULT_PRECISION_MODE == "cpu_float64"
    assert net_default.net.dtype == torch.float64

    # float32_inference_only with online learning (a5_enabled=True) must raise PrecisionPolicyError
    with pytest.raises(PrecisionPolicyError):
        IntegratedLearningNetwork(
            IntegratedNetworkConfig.for_cap3(a5_enabled=True, precision_policy="float32_inference_only")
        )

    # float32_inference_only with a5_enabled=False works for inference, but learn=True still raises
    net_inf = IntegratedLearningNetwork(
        IntegratedNetworkConfig.for_cap3(a5_enabled=False, precision_policy="float32_inference_only")
    )
    sp = _sample_spikes(T=20, n_in=2)
    res_inf = net_inf.run_trial(sp, learn=False)
    assert res_inf.pred in (0, 1)
    with pytest.raises(PrecisionPolicyError):
        net_inf.run_trial(sp, target_y=0, learn=True)

    # Verified mixed_f32_f64 mode runs cleanly with float64 learning state
    net_mixed = IntegratedLearningNetwork(
        IntegratedNetworkConfig.for_cap3(a5_enabled=True, precision_policy="mixed_f32_f64")
    )
    assert net_mixed.net.dtype == torch.float64
    assert net_mixed.net.synapses[0].s_decay.dtype == torch.float32
    res_m = net_mixed.run_trial(sp, target_y=0, learn=True)
    assert res_m.pred in (0, 1)


# ---------------------------------------------------------------------------
# 5. Phase 3 ConsolidationHook extension interface
# ---------------------------------------------------------------------------


def test_consolidation_hook_extension_interface() -> None:
    events = {"init": 0, "filter_calls": 0, "trial_end": 0}

    class RecordingHook(ConsolidationHook):
        def on_network_init(self, network: IntegratedLearningNetwork) -> None:
            events["init"] += 1

        def filter_weight_update(self, edge_idx: int, w_old: float, dw: float, context_id=None) -> float:
            events["filter_calls"] += 1
            return 0.0  # Freeze weights via hook

        def on_trial_end(self, network: IntegratedLearningNetwork, trial_result, context_id=None) -> None:
            events["trial_end"] += 1

    net = IntegratedLearningNetwork(IntegratedNetworkConfig.for_cap3(), consolidation_hook=RecordingHook())
    assert events["init"] == 1
    w0 = [float(s.w.item()) for s in net.net.synapses]
    res = net.run_trial(_sample_spikes(T=40, n_in=2), target_y=0, learn=True, context_id="task_1")
    w1 = [float(s.w.item()) for s in net.net.synapses]
    assert events["filter_calls"] == 8
    assert events["trial_end"] == 1
    assert res.max_abs_dw == 0.0
    assert w1 == w0
