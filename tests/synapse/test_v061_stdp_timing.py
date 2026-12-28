"""v0.6.1 deterministic unit tests for ThreeFactorSTDP delayed synaptic arrival timing.

Covers:
1. delay_ms == 0.0 (exact match with zero-delay STDP)
2. delay_ms > 0.0 (exact arrival shift by delay_ms)
3. Events on opposite sides of a post-spike timestamp:
   - t_emit < t_post < t_emit + delay_ms -> LTD (negative eligibility)
   - t_emit + delay_ms < t_post -> LTP (positive eligibility)
4. Simultaneous arrival and post-spike (t_arrival == t_post -> neutral Delta_t = 0)
5. Multiple in-flight delayed spikes queued concurrently (FIFO/order integrity, zero drops/dups)
6. End-to-end MicrocircuitNetworkV1 check confirming delay_ms is applied once and only once
   while STP (u, x) release and weight capture remain at t_emit.
"""
from __future__ import annotations

import math

import pytest
import torch

from unified_neuron_synapse.config import (
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)
from unified_neuron_synapse.network.microcircuit import DirectedEdge, MicrocircuitNetworkV1
from unified_neuron_synapse.plasticity.three_factor_stdp import ThreeFactorSTDP


def _make_stdp() -> ThreeFactorSTDP:
    return ThreeFactorSTDP(
        PlasticityConfig(
            enabled=True,
            tau_pre_ms=20.0,
            tau_post_ms=20.0,
            tau_e_ms=100.0,
            a_plus=1.0,
            a_minus=0.5,
            eta=0.1,
            w_min=0.0,
            w_max=5.0,
        ),
        num_synapses=1,
    )


def test_zero_delay_matches_immediate_stdp() -> None:
    """delay_ms == 0.0 matches immediate pre-then-post LTP exactly."""
    s_ref = _make_stdp()
    s_new = _make_stdp()

    # Pre at t=2.0 ms, post at t=5.0 ms (Delta_t = +3.0 ms)
    s_new.enqueue_pre_spike(0, t_emit_ms=2.0, delay_ms=0.0)
    for step in range(10):  # 0..10 ms in 1.0 ms steps
        t_next = (step + 1) * 1.0
        post_ev = [(5.0, 0)] if abs(t_next - 5.0) < 1e-9 else []
        s_new.step_events(dt_ms=1.0, post_spike_events=post_ev)

        s_ref.step_decay(1.0)
        if abs(t_next - 2.0) < 1e-9:
            s_ref.on_pre_spikes(torch.tensor([True]))
        if abs(t_next - 5.0) < 1e-9:
            s_ref.on_post_spikes(torch.tensor([True]))

    assert math.isclose(float(s_new.p[0]), float(s_ref.p[0]), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(s_new.r[0]), float(s_ref.r[0]), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(s_new.e[0]), float(s_ref.e[0]), rel_tol=1e-12, abs_tol=1e-12)
    assert float(s_new.e[0]) > 0.0


def test_positive_delay_shifts_arrival_exact() -> None:
    """Pre emitted at t=1.0 with delay=10.0 arrives at t=11.0; p stays 0 until t=11.0."""
    s = _make_stdp()
    t_arr = s.enqueue_pre_spike(0, t_emit_ms=1.0, delay_ms=10.0)
    assert math.isclose(t_arr, 11.0, abs_tol=1e-12)
    assert s.pending_pre_arrivals == 1

    # Advance to t=10.0 ms: must not have arrived yet
    for _ in range(20):
        s.step_events(dt_ms=0.5)
    assert float(s.p[0]) == 0.0
    assert s.pending_pre_arrivals == 1

    # Advance across t=11.0 ms (step 10.5..11.0)
    s.step_events(dt_ms=0.5)
    assert float(s.p[0]) == 0.0
    s.step_events(dt_ms=0.5)
    assert math.isclose(float(s.p[0]), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert s.pending_pre_arrivals == 0


def test_opposite_sides_of_post_spike_ltd_vs_ltp() -> None:
    """t_emit < t_post < t_emit + delay_ms produces LTD; t_emit + delay_ms < t_post produces LTP."""
    # Case A: t_emit=2.0, delay=10.0 -> t_arrival=12.0; t_post=7.0 -> anti-causal LTD!
    s_ltd = _make_stdp()
    s_ltd.enqueue_pre_spike(0, t_emit_ms=2.0, delay_ms=10.0)
    for k in range(30):  # 0..15 ms, dt=0.5
        t_lo = k * 0.5
        t_hi = (k + 1) * 0.5
        post_ev = [(7.0, 0)] if t_lo < 7.0 <= t_hi else []
        s_ltd.step_events(dt_ms=0.5, post_spike_events=post_ev)
    expected_ltd = -0.5 * math.exp(-5.0 / 20.0) * math.exp(-3.0 / 100.0)
    assert float(s_ltd.e[0]) < 0.0
    assert math.isclose(float(s_ltd.e[0]), expected_ltd, rel_tol=1e-11, abs_tol=1e-12)

    # Case B: t_emit=2.0, delay=3.0 -> t_arrival=5.0; t_post=7.0 -> causal LTP!
    s_ltp = _make_stdp()
    s_ltp.enqueue_pre_spike(0, t_emit_ms=2.0, delay_ms=3.0)
    for k in range(30):  # 0..15 ms, dt=0.5
        t_lo = k * 0.5
        t_hi = (k + 1) * 0.5
        post_ev = [(7.0, 0)] if t_lo < 7.0 <= t_hi else []
        s_ltp.step_events(dt_ms=0.5, post_spike_events=post_ev)
    expected_ltp = +1.0 * math.exp(-2.0 / 20.0) * math.exp(-8.0 / 100.0)
    assert float(s_ltp.e[0]) > 0.0
    assert math.isclose(float(s_ltp.e[0]), expected_ltp, rel_tol=1e-11, abs_tol=1e-12)


def test_simultaneous_arrival_and_post_spike_is_neutral() -> None:
    """When t_arrival == t_post with zero prior traces, eligibility remains identically 0.0."""
    s = _make_stdp()
    s.enqueue_pre_spike(0, t_emit_ms=2.0, delay_ms=5.0)  # t_arrival = 7.0
    for k in range(20):  # 0..10 ms, dt=0.5
        t_lo = k * 0.5
        t_hi = (k + 1) * 0.5
        post_ev = [(7.0, 0)] if t_lo < 7.0 <= t_hi else []
        s.step_events(dt_ms=0.5, post_spike_events=post_ev)
    assert math.isclose(float(s.e[0]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(s.p[0]), math.exp(-3.0 / 20.0), rel_tol=1e-12)
    assert math.isclose(float(s.r[0]), math.exp(-3.0 / 20.0), rel_tol=1e-12)


def test_multiple_inflight_delayed_spikes_no_drop_or_duplication() -> None:
    """Four concurrent in-flight delayed spikes arrive at exact distinct times without loss or duplication."""
    s = _make_stdp()
    emits = [1.0, 3.0, 5.0, 7.0]
    delay = 12.0  # arrivals at 13.0, 15.0, 17.0, 19.0
    for t_em in emits:
        s.enqueue_pre_spike(0, t_emit_ms=t_em, delay_ms=delay)
    assert s.pending_pre_arrivals == 4

    p_at_20 = sum(math.exp(-(20.0 - (t_em + delay)) / 20.0) for t_em in emits)
    for _ in range(40):  # 0..20 ms, dt=0.5
        s.step_events(dt_ms=0.5)
    assert s.pending_pre_arrivals == 0
    assert math.isclose(float(s.p[0]), p_at_20, rel_tol=1e-12, abs_tol=1e-12)


def test_microcircuit_applies_delay_once_and_only_once() -> None:
    """End-to-end MicrocircuitNetworkV1 check: delay_ms applied exactly once; STP remains at t_emit."""
    in_cfg = NeuronConfig(
        point_neuron=True, num_dendrites=0, spike_mode="lif",
        c_soma_pF=20.0, g_leak_soma_nS=4.0, v_thresh_ais_mV=-50.0, v_reset_ais_mV=-71.0, t_ref_ms=1.5,
    )
    out_cfg = NeuronConfig(
        point_neuron=True, num_dendrites=0, spike_mode="lif",
        c_soma_pF=20.0, g_leak_soma_nS=4.0, v_thresh_ais_mV=-50.0, v_reset_ais_mV=-71.0, t_ref_ms=1.5,
    )
    delay_ms = 10.0
    dt_ms = 0.5
    edge = DirectedEdge(
        pre_id=0,
        post_id=1,
        target_compartment="soma",
        synapse_config=SynapseConfig(
            receptor="AMPA", g_bar_nS=0.1, delay_ms=delay_ms,
            u_baseline=0.5, tau_d_ms=100.0, facilitation_enabled=False, tau_decay_ms=5.0, w_init=1.0,
        ),
        plasticity_config=PlasticityConfig(
            enabled=True, tau_pre_ms=20.0, tau_post_ms=20.0, tau_e_ms=100.0,
            a_plus=1.0, a_minus=0.5, eta=0.1, w_min=0.0, w_max=5.0,
        ),
    )
    net = MicrocircuitNetworkV1(
        neuron_configs=[in_cfg, out_cfg],
        edges=[edge],
        solver=SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64"),
        modulation=ModulationConfig(),
        device="cpu",
    )

    t_emit = None
    t_p_jump = None
    stp_updated_at_emit = False

    for step_idx in range(40):  # 0..20 ms
        i_ext = {}
        if step_idx == 2:  # drive pre spike around t=1.0..1.5 ms
            i_ext[0] = torch.tensor([[3000.0]], dtype=torch.float64)
        outs = net.step(i_ext_by_neuron=i_ext, dt_ms=dt_ms)
        if bool(outs[0].spikes[0].item()):
            t_emit = float(outs[0].spike_times_ms[0].item())
            # STP x must have depleted immediately at t_emit (release semantics unchanged)
            stp_updated_at_emit = float(net.synapses[0].x[0].item()) < 0.99
            # STDP pre trace p must still be 0.0 at t_emit (not prematurely updated!)
            assert float(net.plasticity[0].p[0].item()) == 0.0
        if t_p_jump is None and float(net.plasticity[0].p[0].item()) > 0.5:
            t_p_jump = net.t_ms

    assert t_emit is not None
    assert stp_updated_at_emit
    assert t_p_jump is not None
    # Arrival step end must be within one dt of t_emit + delay_ms (applied ONCE, not 2*delay_ms!)
    expected_arrival = t_emit + delay_ms
    assert expected_arrival - 1e-9 <= t_p_jump <= expected_arrival + dt_ms + 1e-9
    # Confirm no second phantom arrival occurred near t_emit + 2*delay_ms
    p_before_2d = float(net.plasticity[0].p[0].item())
    for _ in range(30):  # advance another 15 ms past t_emit + 2*delay_ms
        net.step(dt_ms=dt_ms)
    assert float(net.plasticity[0].p[0].item()) < p_before_2d
