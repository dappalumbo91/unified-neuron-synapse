"""Unit tests for the v0.8.0 Phase 1 explicit precision policy and mixed-precision candidate."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest
import torch

from unified_neuron_synapse import (
    DEFAULT_PRECISION_MODE,
    MIXED_PRECISION_VERIFIED,
    PRECISION_MODES,
    PrecisionPolicy,
    PrecisionPolicyError,
    enforce_policy,
    resolve_learning_dtype,
)
from unified_neuron_synapse.config import (
    NeuronConfig,
    PlasticityConfig,
    PrecisionPolicy as ConfigPrecisionPolicy,
    SolverConfig,
    SynapseConfig,
)
from unified_neuron_synapse.network import DirectedEdge, MicrocircuitNetworkV1
from unified_neuron_synapse.neuron import UnifiedNeuronV1
from unified_neuron_synapse.plasticity import ThreeFactorSTDP
from unified_neuron_synapse.synapse import DynamicSynapseV1

CUDA = torch.cuda.is_available()


# ----------------------------------------------------------------------------- modes / config
def test_four_policy_modes_are_defined() -> None:
    assert PRECISION_MODES == ("cpu_float64", "cuda_float64", "mixed_f32_f64", "float32_inference_only")
    for mode in PRECISION_MODES:
        assert PrecisionPolicy(mode).mode == mode
    with pytest.raises(ValueError):
        PrecisionPolicy("float16")


def test_default_policy_is_cpu_float64_reference() -> None:
    assert DEFAULT_PRECISION_MODE == "cpu_float64"
    pol = PrecisionPolicy()
    assert pol.mode == "cpu_float64"
    assert pol.state_dtype == torch.float64
    assert pol.synaptic_buffer_dtype == torch.float64
    assert pol.allow_diagnostic_float32_learning is False
    res = resolve_learning_dtype(None)
    assert res.effective_mode == "cpu_float64"
    assert res.learning_dtype == "float64"
    assert res.fallback_applied is False


def test_config_reexports_and_serialization_roundtrip() -> None:
    assert ConfigPrecisionPolicy is PrecisionPolicy
    for mode in PRECISION_MODES:
        pol = PrecisionPolicy(mode)
        payload = json.loads(json.dumps(asdict(pol)))
        assert payload == {"mode": mode, "allow_diagnostic_float32_learning": False}
        assert PrecisionPolicy(**payload) == pol
        alloc = json.loads(json.dumps(pol.allocation()))
        assert set(alloc) == {
            "neuron_membrane_state_and_adex_reset_substeps",
            "adaptation_w_ais",
            "stp_u_x",
            "eligibility_p_r_e",
            "plasticity_master_weights",
            "a5_updates_and_weight_bound_checks",
            "passive_synaptic_receptor_buffers",
            "delivered_conductance_to_neuron",
        }
    # Legacy solver dtype default is unchanged by the policy layer.
    assert SolverConfig().dtype == "float64"


def test_verified_float64_paths_resolve_without_fallback() -> None:
    for mode in ("cpu_float64", "cuda_float64"):
        res = resolve_learning_dtype(mode, online_learning=True)
        assert res.effective_mode == mode
        assert res.learning_dtype == "float64"
        assert res.fallback_applied is False


# ----------------------------------------------------------------------------- guards
def test_float32_inference_only_falls_back_for_online_learning() -> None:
    res = resolve_learning_dtype("float32_inference_only", online_learning=True)
    assert res.fallback_applied is True
    assert res.effective_mode == "cpu_float64"
    assert res.learning_dtype == "float64"
    res_cuda = resolve_learning_dtype("float32_inference_only", online_learning=True, device="cuda")
    assert res_cuda.fallback_applied is True
    assert res_cuda.effective_mode == "cuda_float64"
    with pytest.raises(PrecisionPolicyError):
        enforce_policy("float32_inference_only", online_learning=True, raise_on_violation=True)
    # Inference without online plasticity may stay float32.
    inf = resolve_learning_dtype("float32_inference_only", online_learning=False)
    assert inf.fallback_applied is False
    assert inf.learning_dtype == "float32"


def test_float32_inference_only_blocks_plasticity_updates() -> None:
    pol = PrecisionPolicy("float32_inference_only")
    assert pol.online_learning_allowed is False
    plast = ThreeFactorSTDP(PlasticityConfig(enabled=True), precision_policy=pol)
    plast.e = torch.ones_like(plast.e)
    with pytest.raises(PrecisionPolicyError):
        plast.apply_modulator(torch.ones(1, dtype=plast.dtype), 1.0)


def test_float32_inference_only_blocks_network_learning_step() -> None:
    net = _small_circuit("cpu", PrecisionPolicy("float32_inference_only"))
    net.step(modulator_delta=0.0)  # forward simulation is allowed
    with pytest.raises(PrecisionPolicyError):
        net.step(modulator_delta=1.0)


def test_diagnostic_float32_learning_requires_explicit_override() -> None:
    pol = PrecisionPolicy("float32_inference_only").with_diagnostic_float32_learning(True)
    assert pol.online_learning_allowed is True
    res = resolve_learning_dtype(pol, online_learning=True)
    assert res.fallback_applied is False
    assert res.learning_dtype == "float32"
    plast = ThreeFactorSTDP(PlasticityConfig(enabled=True), precision_policy=pol)
    out = plast.apply_modulator(torch.ones(1, dtype=plast.dtype), 1.0)
    assert out.dtype == torch.float32


def test_mixed_precision_resolution_matches_audit_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    from unified_neuron_synapse import precision

    for verified in (False, True):
        # Exercise both states so the unverified-candidate fallback remains tested after verification.
        monkeypatch.setattr(precision, "MIXED_PRECISION_VERIFIED", verified)
        for dev, fallback in ((None, "cpu_float64"), ("cuda", "cuda_float64")):
            res = resolve_learning_dtype("mixed_f32_f64", online_learning=True, device=dev)
            assert res.learning_dtype == "float64"
            if verified:
                assert res.fallback_applied is False
                assert res.effective_mode == "mixed_f32_f64"
            else:
                assert res.fallback_applied is True
                assert res.effective_mode == fallback
            # The default and the pure-float32 guard do not depend on mixed-precision verification.
            assert resolve_learning_dtype(None).effective_mode == "cpu_float64"
            f32 = resolve_learning_dtype("float32_inference_only", online_learning=True, device=dev)
            assert f32.fallback_applied is True and f32.learning_dtype == "float64"


def test_audit_artifact_agrees_with_module_verification_flag() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "docs" / "validation" / "V0_8_0_PHASE1_PRECISION_AUDIT.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["mixed_precision_verified"] is not None
    assert bool(data["mixed_precision_verified"]) is bool(MIXED_PRECISION_VERIFIED)
    pb = data["probe_1b_microcircuit_learning"]
    assert pb["seeds"] == [201, 202, 203, 204, 205]
    for mode in ("cuda_float64", "cpu_mixed_f32_f64", "cuda_mixed_f32_f64"):
        gates = pb["comparisons"][mode]["gates"]
        assert len(gates) == 15
        assert pb["comparisons"][mode]["all_gates_passed"] == all(gates.values())
        assert set(pb["comparisons"][mode]["per_seed"]) == {"201", "202", "203", "204", "205"}
    mixed_pass = all(data["verdicts"][m]["all_gates_passed"] for m in ("cpu_mixed_f32_f64", "cuda_mixed_f32_f64"))
    assert mixed_pass is bool(MIXED_PRECISION_VERIFIED)

    import hashlib
    ledger = (Path(__file__).resolve().parents[1] / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl").read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b"".join(ledger[:46])).hexdigest() == "d6e6be3e03b6822f3e756a39c0c2160fdf48f01a1a5c01c08f07b4b3c05a7fc9"


# ----------------------------------------------------------------------------- dtype allocation
def _k2_cfg() -> NeuronConfig:
    return NeuronConfig(point_neuron=False, num_dendrites=2, spike_mode="adex")


def _small_circuit(device: str, policy) -> MicrocircuitNetworkV1:
    inp = NeuronConfig(point_neuron=True, num_dendrites=0, spike_mode="lif", c_soma_pF=20.0,
                       g_leak_soma_nS=4.0, v_thresh_ais_mV=-50.0, v_reset_ais_mV=-71.0, t_ref_ms=1.5)
    out = NeuronConfig(point_neuron=False, num_dendrites=2, spike_mode="adex", c_dend_pF=35.0,
                       c_soma_pF=70.0, c_ais_pF=18.0, g_leak_dend_nS=2.0, g_leak_soma_nS=4.0,
                       g_leak_ais_nS=1.0, v_thresh_ais_mV=-44.0, delta_t_ais_mV=2.0,
                       b_ais_pA=20.0, tau_w_ais_ms=80.0, t_ref_ms=2.0)
    edges = []
    for pre in range(2):
        for d_ms, comp in ((1.0, "dend_0"), (19.0, "dend_1")):
            syn = SynapseConfig(receptor="AMPA", g_bar_nS=65.0, delay_ms=d_ms, u_baseline=0.35,
                                tau_d_ms=150.0, tau_f_ms=100.0, facilitation_enabled=True,
                                tau_decay_ms=6.0, w_init=0.6)
            pl = PlasticityConfig(enabled=True, tau_pre_ms=20.0, tau_post_ms=20.0, tau_e_ms=120.0,
                                  a_plus=1.0, a_minus=0.5, eta=0.22, w_min=0.05, w_max=2.0)
            edges.append(DirectedEdge(pre, 2, comp, syn, pl))
    return MicrocircuitNetworkV1(
        neuron_configs=[inp, inp, out],
        edges=edges,
        solver=SolverConfig(dt_ms=0.5, adex_substeps=4),
        device=device,
        precision_policy=policy,
    )


@pytest.mark.parametrize(
    "mode,device,state,buffer",
    [
        ("cpu_float64", "cpu", torch.float64, torch.float64),
        ("mixed_f32_f64", "cpu", torch.float64, torch.float32),
        ("float32_inference_only", "cpu", torch.float32, torch.float32),
        pytest.param("cuda_float64", "cuda", torch.float64, torch.float64,
                     marks=pytest.mark.skipif(not CUDA, reason="CUDA not available")),
        pytest.param("mixed_f32_f64", "cuda", torch.float64, torch.float32,
                     marks=pytest.mark.skipif(not CUDA, reason="CUDA not available")),
    ],
)
def test_dtype_allocation_per_mode(mode: str, device: str, state: torch.dtype, buffer: torch.dtype) -> None:
    pol = PrecisionPolicy(mode)
    solver = SolverConfig(dt_ms=0.5, adex_substeps=4)
    n = UnifiedNeuronV1(_k2_cfg(), solver=solver, batch_size=2, device=device, precision_policy=pol)
    assert n.dtype == state
    s = DynamicSynapseV1(SynapseConfig(delay_ms=1.0), solver=solver, device=device, precision_policy=pol)
    assert s.dtype == state
    assert s.w.dtype == state  # plasticity master weights
    assert s.u.dtype == state and s.x.dtype == state  # STP (u, x)
    for buf in (s.s_decay, s.s_rise, s.sw_decay, s.sw_rise):
        assert buf.dtype == buffer  # passive receptor buffers
    assert s.conductance_nS.dtype == state  # delivered conductance promoted to state dtype
    p = ThreeFactorSTDP(PlasticityConfig(), device=device, precision_policy=pol)
    assert p.dtype == state
    assert p.p.dtype == state and p.r.dtype == state and p.e.dtype == state  # eligibility traces

    net = _small_circuit(device, pol)
    assert net.dtype == state
    for neuron in net.neurons:
        assert neuron.dtype == state
    for syn in net.synapses:
        assert syn.w.dtype == state and syn.u.dtype == state and syn.x.dtype == state
        assert syn.sw_decay.dtype == buffer
    for plast in net.plasticity:
        assert plast.e.dtype == state


def test_no_policy_keeps_legacy_solver_dtype_behavior() -> None:
    for dtype_str, dt in (("float64", torch.float64), ("float32", torch.float32)):
        solver = SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dtype_str)
        n = UnifiedNeuronV1(_k2_cfg(), solver=solver, batch_size=1)
        s = DynamicSynapseV1(SynapseConfig(delay_ms=1.0), solver=solver)
        assert n.dtype == dt
        assert s.dtype == dt and s.sw_decay.dtype == dt
        net = _small_circuit("cpu", None)
        assert net.precision_policy is None


def test_mixed_bound_checks_stay_float64() -> None:
    pol = PrecisionPolicy("mixed_f32_f64")
    plast = ThreeFactorSTDP(PlasticityConfig(enabled=True, w_min=0.05, w_max=2.0, eta=0.5), precision_policy=pol)
    plast.e = torch.full_like(plast.e, 100.0)
    s = DynamicSynapseV1(SynapseConfig(delay_ms=1.0, w_init=1.9), precision_policy=pol)
    new_w = plast.apply_modulator(s.w, 1.0)
    assert new_w.dtype == torch.float64
    assert float(new_w[0]) == pytest.approx(2.0)
    plast.e = torch.full_like(plast.e, -100.0)
    new_w = plast.apply_modulator(s.w, 1.0)
    assert float(new_w[0]) == pytest.approx(0.05)


# ----------------------------------------------------------------------------- equivalence
def test_cpu_mixed_matches_cpu_float64_neuron_short_run() -> None:
    solver = SolverConfig(dt_ms=0.5, adex_substeps=4)
    ref = UnifiedNeuronV1(_k2_cfg(), solver=solver, batch_size=4, precision_policy="cpu_float64")
    mix = UnifiedNeuronV1(_k2_cfg(), solver=solver, batch_size=4, precision_policy="mixed_f32_f64")
    gen = torch.Generator().manual_seed(801)
    spikes = 0
    for kind in ("step", "step_fast"):
        ref.reset_state()
        mix.reset_state()
        for _ in range(200):
            g = torch.zeros((4, 4), dtype=torch.float64)
            g[:, 0] = 6.0 + 14.0 * torch.rand(4, generator=gen, dtype=torch.float64)
            g[:, 1] = 4.0 + 10.0 * torch.rand(4, generator=gen, dtype=torch.float64)
            if kind == "step":
                a = ref.step(g_ampa_nS=g, dt_ms=0.5)
                b = mix.step(g_ampa_nS=g, dt_ms=0.5)
            else:
                a = ref.step_fast(g_ampa_nS=g, dt_ms=0.5, fixed_substeps=4)
                b = mix.step_fast(g_ampa_nS=g, dt_ms=0.5, fixed_substeps=4)
            assert torch.equal(a.spikes, b.spikes)
            assert torch.equal(a.v_mV, b.v_mV)
            assert torch.equal(a.w_ais_pA, b.w_ais_pA)
            spikes += int(a.spikes.sum())
    assert spikes > 0


def test_cpu_mixed_matches_cpu_float64_synapse_short_run() -> None:
    solver = SolverConfig(dt_ms=0.5, adex_substeps=4)
    cfg = SynapseConfig(receptor="AMPA", g_bar_nS=65.0, delay_ms=1.0, u_baseline=0.35,
                        tau_d_ms=150.0, tau_f_ms=100.0, facilitation_enabled=True, tau_decay_ms=6.0)
    ref = DynamicSynapseV1(cfg, solver=solver, precision_policy="cpu_float64")
    mix = DynamicSynapseV1(cfg, solver=solver, precision_policy="mixed_f32_f64")
    assert mix.sw_decay.dtype == torch.float32
    max_dg = 0.0
    for t in range(300):
        spike = torch.tensor([t % 17 == 0])
        gr = ref.step(dt_ms=0.5, pre_spikes=spike)
        gm = mix.step(dt_ms=0.5, pre_spikes=spike)
        assert gm.dtype == torch.float64
        max_dg = max(max_dg, float((gr - gm).abs().max()))
        assert torch.equal(ref.u, mix.u) and torch.equal(ref.x, mix.x)
    # Only the passive receptor buffers are float32; conductance stays within float32 round-off.
    assert max_dg <= 1e-4


def _drive(net: MicrocircuitNetworkV1, steps: int, learn: bool):
    gen = torch.Generator().manual_seed(802)
    trace = []
    for t in range(steps):
        i_ext = {}
        for ni in (0, 1):
            cur = torch.zeros((1, net.neurons[ni].n_comp), dtype=torch.float64)
            cur[0, net.neurons[ni].soma_idx] = 900.0 if (t + 7 * ni) % 23 < 3 else 0.0
            i_ext[ni] = cur
        delta = 0.0
        if learn and t % 40 == 39:
            delta = 1.0 if torch.rand(1, generator=gen).item() > 0.5 else -1.0
        outs = net.step(i_ext_by_neuron=i_ext, modulator_delta=delta, dt_ms=0.5)
        trace.append(torch.cat([o.v_mV.reshape(-1).cpu() for o in outs]).clone())
        trace[-1] = torch.cat([trace[-1], torch.cat([o.spikes.reshape(-1).cpu().to(torch.float64) for o in outs])])
    return torch.stack(trace)


def test_cpu_mixed_matches_cpu_float64_microcircuit_learning_short_run() -> None:
    ref = _small_circuit("cpu", "cpu_float64")
    mix = _small_circuit("cpu", "mixed_f32_f64")
    a = _drive(ref, 400, learn=True)
    b = _drive(mix, 400, learn=True)
    # Receptor buffers are float32 in mixed mode, so agreement is checked against the frozen
    # v0.7.2 WP1 float32 behavioral column (voltage MAE <= 0.05 mV, spike mismatch <= 0.5%).
    d = (a - b).abs()
    nv = sum(n.n_comp for n in ref.neurons)
    assert d[:, :nv].mean().item() <= 0.05
    assert d[:, :nv].max().item() <= 0.05
    assert int((d[:, nv:] > 0.5).sum()) == 0
    assert int(a[:, nv:].sum()) > 0
    for sr, sm in zip(ref.synapses, mix.synapses):
        assert sm.w.dtype == torch.float64
        assert (sr.w - sm.w).abs().max().item() <= 0.01  # frozen float32 final-weight MAE gate
        assert (sr.u - sm.u).abs().max().item() <= 1e-3  # frozen float32 STP gate
        assert (sr.x - sm.x).abs().max().item() <= 1e-3  # frozen float32 STP gate
    for pr, pm in zip(ref.plasticity, mix.plasticity):
        assert (pr.e - pm.e).abs().max().item() <= 0.05  # frozen float32 eligibility max gate
    # Weights must actually have been updated by learning for the comparison to be meaningful.
    assert any(abs(float(s.w[0]) - 0.6) > 0 for s in ref.synapses)
