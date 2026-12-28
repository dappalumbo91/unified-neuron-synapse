"""v0.8.0 Phase 3 unit & integration tests for Continual Learning & Consolidation."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from unified_neuron_synapse import (
    BudgetedReplayHook,
    CompositeConsolidationHook,
    ConsolidationHookConfig,
    ContextGatedSubpopulationHook,
    FastSlowWeightsHook,
    ImportanceProtectionHook,
    IntegratedLearningNetwork,
    IntegratedNetworkConfig,
    PrecisionPolicyError,
    build_consolidation_hook,
)


def _make_trial(active_channels: tuple[int, ...], seed: int = 1, T: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sp = np.zeros((T, 4), dtype=np.float64)
    for ch in active_channels:
        idx = rng.choice(np.arange(4, T - 6), size=4, replace=False)
        sp[idx, ch] = 1.0
    return sp


def test_cap7_config_json_roundtrip_single_and_multi_column() -> None:
    cfg1 = IntegratedNetworkConfig.for_cap7(
        seed=101,
        num_columns=1,
        consolidation=ConsolidationHookConfig(
            enabled=True,
            fast_slow_weights=True,
            importance_protection=True,
            consolidation_interval_trials=10,
            fast_slow_consolidate_rate=0.4,
            importance_protection_strength=0.65,
        ),
    )
    cfg2 = IntegratedNetworkConfig.for_cap7(
        seed=102,
        num_columns=2,
        consolidation=ConsolidationHookConfig(
            enabled=True,
            context_gated_subpopulations=True,
            budgeted_replay=True,
            replay_buffer_capacity=12,
            replay_every_n_trials=3,
        ),
    )
    for cfg in (cfg1, cfg2):
        raw = cfg.to_json()
        reloaded = IntegratedNetworkConfig.from_json(raw)
        assert reloaded == cfg


def test_m1_fast_slow_weights_invariant_and_consolidation() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        consolidation=ConsolidationHookConfig(
            enabled=True,
            fast_slow_weights=True,
            fast_slow_consolidate_rate=0.5,
            fast_slow_boundary_decay=0.0,
            consolidation_interval_trials=2,
        ),
    )
    net = IntegratedLearningNetwork(cfg, device="cpu")
    hook = net.consolidation_hook
    assert isinstance(hook, FastSlowWeightsHook)
    assert net.net.dtype == torch.float64
    assert hook.consolidation_state_params() == 8

    for i in range(4):
        sp = _make_trial((0, 1) if i % 2 == 0 else (2, 3), seed=10 + i)
        net.run_trial(sp, target_y=i % 2, learn=True, context_id="task_1")

    # Verify exact float64 invariant: w_slow + w_fast == synapse.w
    for ei in hook.w_slow:
        w_eff = float(net.net.synapses[ei].w.item())
        assert abs((hook.w_slow[ei] + hook.w_fast[ei]) - w_eff) < 1e-12
        assert cfg.plasticity.w_min <= w_eff <= cfg.plasticity.w_max
        assert net.net.synapses[ei].w.dtype == torch.float64

    assert hook.consolidation_events == 2
    net.notify_task_boundary("task_1")
    assert hook.consolidation_events == 3
    # After boundary with boundary_fast_decay=0.0, w_fast resets to 0.0
    for ei in hook.w_fast:
        assert abs(hook.w_fast[ei]) < 1e-12

    summary = hook.budget_summary()
    assert summary["mechanism"] == "fast_slow_weights"
    assert summary["extra_state_params"] == 8
    assert summary["extra_replay_trials"] == 0
    assert summary["uses_context_signal"] is False


def test_m2_importance_protection_scales_updates_after_boundary() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        consolidation=ConsolidationHookConfig(
            enabled=True,
            importance_protection=True,
            importance_protection_strength=0.80,
            importance_damping=0.25,
        ),
    )
    net = IntegratedLearningNetwork(cfg, device="cpu")
    hook = net.consolidation_hook
    assert isinstance(hook, ImportanceProtectionHook)
    assert hook.consolidation_state_params() == 8

    # Before task boundary, all importances are 0
    assert all(v == 0.0 for v in hook.importance.values())
    for i in range(6):
        sp = _make_trial((0, 1) if i % 2 == 0 else (2, 3), seed=20 + i)
        net.run_trial(sp, target_y=i % 2, learn=True, context_id="task_1")

    assert any(v > 0.0 for v in hook.omega_running.values())
    net.notify_task_boundary("task_1")
    assert hook.boundaries_seen == 1
    assert any(v > 0.0 for v in hook.importance.values())

    # Verify filter_weight_update scales down proposed dw on important edges
    important_edge = max(hook.importance, key=lambda k: hook.importance[k])
    dw_raw = 0.05
    dw_filtered = hook.filter_weight_update(important_edge, 1.0, dw_raw, context_id="task_2")
    assert 0.0 < dw_filtered < dw_raw

    summary = hook.budget_summary()
    assert summary["mechanism"] == "importance_protection"
    assert summary["extra_state_params"] == 8
    assert summary["uses_context_signal"] is False


def test_m3_context_gated_subpopulations_isolates_columns() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        num_columns=2,
        consolidation=ConsolidationHookConfig(
            enabled=True,
            context_gated_subpopulations=True,
            inactive_plasticity_gain=0.0,
        ),
    )
    net = IntegratedLearningNetwork(cfg, device="cpu")
    hook = net.consolidation_hook
    assert isinstance(hook, ContextGatedSubpopulationHook)
    acc = net.accounting()
    assert acc.directed_edges == 16
    assert acc.trainable_parameters == 16

    col0_edges = [ei for ei, c in hook.edge_to_column.items() if c == 0]
    col1_edges = [ei for ei, c in hook.edge_to_column.items() if c == 1]
    assert len(col0_edges) == 8
    assert len(col1_edges) == 8

    # Train Task 1 -> should only modify column 0
    w_col1_init = [float(net.net.synapses[ei].w.item()) for ei in col1_edges]
    for i in range(4):
        sp = _make_trial((0, 1) if i % 2 == 0 else (2, 3), seed=30 + i)
        res = net.run_trial(sp, target_y=i % 2, learn=True, context_id="task_1")
        assert res.readout.head_name == "col_0"
    w_col1_after_t1 = [float(net.net.synapses[ei].w.item()) for ei in col1_edges]
    assert w_col1_after_t1 == w_col1_init

    net.notify_task_boundary("task_1")

    # Train Task 2 -> should only modify column 1 and leave column 0 untouched
    w_col0_before_t2 = [float(net.net.synapses[ei].w.item()) for ei in col0_edges]
    for i in range(4):
        sp = _make_trial((2, 3) if i % 2 == 0 else (0, 1), seed=40 + i)
        res = net.run_trial(sp, target_y=i % 2, learn=True, context_id="task_2")
        assert res.readout.head_name == "col_1"
    w_col0_after_t2 = [float(net.net.synapses[ei].w.item()) for ei in col0_edges]
    assert w_col0_after_t2 == w_col0_before_t2

    # Without context_id, falls back to default readout (col_0)
    res_no_ctx = net.run_trial(_make_trial((0, 1), seed=50), learn=False, context_id=None)
    assert res_no_ctx.readout.head_name == net.default_readout_name
    assert hook.budget_summary()["uses_context_signal"] is True


def test_m4_budgeted_replay_accounting_and_bounds() -> None:
    cfg = IntegratedNetworkConfig.for_cap7(
        seed=101,
        consolidation=ConsolidationHookConfig(
            enabled=True,
            budgeted_replay=True,
            replay_buffer_capacity=6,
            replay_every_n_trials=2,
            replay_batch_size=1,
        ),
    )
    net = IntegratedLearningNetwork(cfg, device="cpu")
    hook = net.consolidation_hook
    assert isinstance(hook, BudgetedReplayHook)

    # Task 1: 10 learning trials
    for i in range(10):
        sp = _make_trial((0, 1) if i % 2 == 0 else (2, 3), seed=60 + i)
        net.run_trial(sp, target_y=i % 2, learn=True, context_id="task_1")
    assert hook.replay_trials_executed == 0

    net.notify_task_boundary("task_1")
    assert len(hook._replay_archive) == 6
    # Class balanced (3 of y=0, 3 of y=1)
    ys = [s.target_y for s in hook._replay_archive]
    assert ys.count(0) == 3 and ys.count(1) == 3

    # Task 2: 6 learning trials with replay every 2 trials -> exactly 3 replay trials
    for i in range(6):
        sp = _make_trial((0, 2) if i % 2 == 0 else (1, 3), seed=70 + i)
        net.run_trial(sp, target_y=i % 2, learn=True, context_id="task_2")
    assert hook.replay_trials_executed == 3

    summary = hook.budget_summary()
    assert summary["buffer_capacity"] == 6
    assert summary["stored_replay_trials"] == 6
    assert summary["extra_replay_trials"] == 3
    assert summary["uses_context_signal"] is False


def test_composite_hook_composition_and_precision_enforcement() -> None:
    ccfg = ConsolidationHookConfig(
        enabled=True,
        fast_slow_weights=True,
        importance_protection=True,
        budgeted_replay=True,
        replay_buffer_capacity=4,
        replay_every_n_trials=2,
    )
    hook = build_consolidation_hook(ccfg, seed=101)
    assert isinstance(hook, CompositeConsolidationHook)
    assert len(hook.hooks) == 3

    cfg = IntegratedNetworkConfig.for_cap7(seed=101, consolidation=ccfg)
    net = IntegratedLearningNetwork(cfg, device="cpu")
    assert isinstance(net.consolidation_hook, CompositeConsolidationHook)
    assert net.consolidation_hook.consolidation_state_params() == 16  # 8 fast/slow + 8 importance

    # Float32 inference-only mode must still block online learning even with consolidation enabled
    cfg_inf = IntegratedNetworkConfig.for_cap7(
        seed=101,
        a5_enabled=False,
        consolidation=ConsolidationHookConfig(enabled=True, fast_slow_weights=True),
        precision_policy="float32_inference_only",
    )
    net_inf = IntegratedLearningNetwork(cfg_inf, device="cpu")
    with pytest.raises(PrecisionPolicyError):
        net_inf.run_trial(_make_trial((0, 1), seed=99), target_y=0, learn=True)



