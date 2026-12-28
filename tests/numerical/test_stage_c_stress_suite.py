"""Stage C: Mandatory 19-test numerical stress suite for Unified Artificial Neuron v1 + Dynamic Synapse v1."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

from unified_neuron_synapse import (
    DynamicSynapseV1,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
    ThreeFactorSTDP,
    UnifiedNeuronV1,
    nmda_mg_block,
    solve_neuron_reference,
    surrogate_spike,
)


def run_n01_rest_stability() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2)
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    for _ in range(1000):
        out = n.step(adex_enabled=False)
    max_drift = float(torch.max(torch.abs(out.v_mV - cfg.e_leak_mV)).item())
    return {"id": "N-01", "name": "rest_stability", "max_drift_mV": max_drift, "passed": max_drift < 1e-12}


def run_n02_sign_convention() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2)
    n_pos = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    n_neg = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    n_ampa = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    n_gaba = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))

    i_pos = torch.tensor([[0.0, 0.0, 100.0, 0.0]], dtype=torch.float64)
    i_neg = torch.tensor([[0.0, 0.0, -100.0, 0.0]], dtype=torch.float64)
    g_syn = torch.tensor([[0.0, 0.0, 5.0, 0.0]], dtype=torch.float64)

    for _ in range(50):
        vp = n_pos.step(i_ext_pA=i_pos, adex_enabled=False).v_mV[0, 2].item()
        vn = n_neg.step(i_ext_pA=i_neg, adex_enabled=False).v_mV[0, 2].item()
        va = n_ampa.step(g_ampa_nS=g_syn, adex_enabled=False).v_mV[0, 2].item()
        vg = n_gaba.step(g_gaba_a_nS=g_syn, adex_enabled=False).v_mV[0, 2].item()

    ok = (vp > cfg.e_leak_mV) and (vn < cfg.e_leak_mV) and (va > cfg.e_leak_mV) and (vg < cfg.e_leak_mV)
    return {"id": "N-02", "name": "sign_convention", "v_pos": vp, "v_neg": vn, "v_ampa": va, "v_gaba": vg, "passed": ok}


def run_n03_passive_cable_steady_state() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2)
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    i_ext = torch.tensor([[120.0, -30.0, 50.0, 0.0]], dtype=torch.float64)
    A_ss = torch.diag(n.g_L) - n.G_ax
    rhs_ss = n.g_L * n.E_L + i_ext[0]
    v_analytic = torch.linalg.solve(A_ss, rhs_ss)
    for _ in range(3000):
        out = n.step(i_ext_pA=i_ext, adex_enabled=False)
    max_err = float(torch.max(torch.abs(out.v_mV[0] - v_analytic)).item())
    return {"id": "N-03", "name": "passive_cable_steady_state_analytic", "max_err_mV": max_err, "passed": max_err < 1e-4}


def run_n04_axial_current_conservation() -> Dict[str, Any]:
    torch.manual_seed(42)
    cfg = NeuronConfig(num_dendrites=4)
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1), batch_size=16)
    v_rand = -80.0 + 100.0 * torch.rand((16, 6), dtype=torch.float64)
    iax = n.axial_currents_pA(v_rand)
    max_sum = float(torch.max(torch.abs(iax.sum(dim=1))).item())
    return {"id": "N-04", "name": "axial_current_conservation", "max_abs_sum_pA": max_sum, "passed": max_sum < 1e-11}


def run_n05_dt_convergence() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2)
    t_end = 25.0
    i_vec = np.array([140.0, 30.0, 60.0, 0.0], dtype=np.float64)
    t_eval = np.array([0.0, t_end], dtype=np.float64)
    v_dop, _ = solve_neuron_reference(cfg, (0.0, t_end), t_eval, lambda t: i_vec, adex_enabled=False, method="DOP853")
    v_rad, _ = solve_neuron_reference(cfg, (0.0, t_end), t_eval, lambda t: i_vec, adex_enabled=False, method="Radau")
    ref_diff = float(np.max(np.abs(v_dop[-1] - v_rad[-1])))

    errs = {}
    for dt in (0.1, 0.05, 0.025):
        n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=dt))
        steps = int(round(t_end / dt))
        i_t = torch.tensor(i_vec, dtype=torch.float64).unsqueeze(0)
        for _ in range(steps):
            out = n.step(i_ext_pA=i_t, adex_enabled=False)
        errs[str(dt)] = float(np.max(np.abs(out.v_mV[0].numpy() - v_dop[-1])))

    order_1 = math.log2(errs["0.1"] / errs["0.05"])
    order_2 = math.log2(errs["0.05"] / errs["0.025"])
    ok = (ref_diff < 1e-7) and (errs["0.1"] > errs["0.05"] > errs["0.025"]) and (order_1 > 0.9) and (order_2 > 0.9) and (errs["0.1"] < 0.05)
    return {
        "id": "N-05",
        "name": "dt_convergence_vs_scipy_dop853_radau",
        "dop853_vs_radau_diff_mV": ref_diff,
        "err_0.1ms_mV": errs["0.1"],
        "err_0.05ms_mV": errs["0.05"],
        "err_0.025ms_mV": errs["0.025"],
        "order_0.1_to_0.05": order_1,
        "order_0.05_to_0.025": order_2,
        "passed": ok,
    }


def run_n06_adex_fi_and_boundedness() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2)
    i_sub = np.array([0.0, 0.0, 120.0, 0.0], dtype=np.float64)
    v_ref, _ = solve_neuron_reference(cfg, (0.0, 30.0), np.array([0.0, 30.0]), lambda t: i_sub, adex_enabled=True, method="DOP853")
    n_sub = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    i_sub_t = torch.tensor(i_sub, dtype=torch.float64).unsqueeze(0)
    for _ in range(300):
        out_sub = n_sub.step(i_ext_pA=i_sub_t, adex_enabled=True)
    sub_err = float(np.max(np.abs(out_sub.v_mV[0].numpy() - v_ref[-1])))

    currents = [0.0, 200.0, 400.0, 700.0, 1200.0]
    counts = []
    all_finite = True
    for cur in currents:
        n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
        i_t = torch.tensor([[0.0, 0.0, cur, 0.0]], dtype=torch.float64)
        c = 0
        for _ in range(1500):
            out = n.step(i_ext_pA=i_t, adex_enabled=True)
            if not (torch.all(torch.isfinite(out.v_mV)) and torch.all(torch.isfinite(out.w_ais_pA))):
                all_finite = False
            if bool(out.spikes[0]):
                c += 1
        counts.append(c)
    monotonic = all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1)) and (counts[-1] > counts[0])
    ok = all_finite and monotonic and (sub_err < 0.05)
    return {"id": "N-06", "name": "adex_fi_and_boundedness", "subthreshold_err_vs_dop853_mV": sub_err, "fi_counts_150ms": counts, "passed": ok}


def run_n07_reset_and_refractory() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2, t_ref_ms=2.0)
    n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    i_t = torch.tensor([[0.0, 0.0, 650.0, 0.0]], dtype=torch.float64)
    spike_t = None
    soma_at_spike = None
    ais_clamped_steps = 0
    soma_changed_during_ref = False
    soma_prev = None
    for _ in range(600):
        out = n.step(i_ext_pA=i_t, adex_enabled=True)
        if spike_t is None and bool(out.spikes[0]):
            spike_t = float(out.spike_times_ms[0])
            soma_at_spike = float(out.v_mV[0, 2])
            soma_prev = soma_at_spike
        elif spike_t is not None and (out.t_ms - spike_t) < (cfg.t_ref_ms - 0.15):
            assert not bool(out.spikes[0]), "Fired during refractory period!"
            if abs(float(out.v_mV[0, 3]) - cfg.v_reset_ais_mV) < 1e-9:
                ais_clamped_steps += 1
            if abs(float(out.v_mV[0, 2]) - soma_prev) > 1e-6:
                soma_changed_during_ref = True
            soma_prev = float(out.v_mV[0, 2])
    ok = (spike_t is not None) and (soma_at_spike > cfg.v_reset_ais_mV + 2.0) and (ais_clamped_steps >= 15) and soma_changed_during_ref
    return {
        "id": "N-07", "name": "reset_and_refractory_ais_only",
        "spike_t_ms": spike_t, "soma_at_spike_mV": soma_at_spike,
        "ais_clamped_steps": ais_clamped_steps, "soma_integrated_during_ref": soma_changed_during_ref,
        "passed": ok,
    }


def run_n08_inhibition_location_and_egaba() -> Dict[str, Any]:
    epsp_ais = {}
    for loc_idx, name in [(0, "dend_0"), (2, "soma"), (3, "ais")]:
        cfg = NeuronConfig(num_dendrites=2, e_gaba_a_mV=-75.0)
        n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
        g_ampa = torch.tensor([[6.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        g_gaba = torch.zeros((1, 4), dtype=torch.float64)
        g_gaba[0, loc_idx] = 15.0
        for _ in range(150):
            out = n.step(g_ampa_nS=g_ampa, g_gaba_a_nS=g_gaba, adex_enabled=False)
        epsp_ais[name] = float(out.v_mV[0, 3])

    v_regimes = {}
    for e_g in (-75.0, -71.0, -65.0):
        cfg = NeuronConfig(num_dendrites=2, e_gaba_a_mV=e_g)
        n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
        g_gaba = torch.tensor([[0.0, 0.0, 10.0, 0.0]], dtype=torch.float64)
        for _ in range(150):
            out = n.step(g_gaba_a_nS=g_gaba, adex_enabled=False)
        v_regimes[str(e_g)] = float(out.v_mV[0, 2])

    ok = (epsp_ais["ais"] < epsp_ais["dend_0"]) and (v_regimes["-75.0"] < v_regimes["-71.0"] < v_regimes["-65.0"])
    return {"id": "N-08", "name": "inhibition_location_and_egaba", "epsp_ais_mV": epsp_ais, "v_regimes_mV": v_regimes, "passed": ok}


def run_s01_tm_pulse_train_analytic() -> Dict[str, Any]:
    isi = 20.0
    max_err = 0.0
    for fac in (False, True):
        cfg = SynapseConfig(u_baseline=0.3, tau_d_ms=200.0, tau_f_ms=100.0, facilitation_enabled=fac, delay_ms=1.0)
        syn = DynamicSynapseV1(cfg, SolverConfig(dt_ms=0.1))
        u_a, x_a = cfg.u_baseline, 1.0
        for k in range(5):
            t_sp = k * isi
            if k > 0:
                if fac:
                    u_a = cfg.u_baseline + (u_a - cfg.u_baseline) * math.exp(-isi / cfg.tau_f_ms)
                x_a = 1.0 - (1.0 - x_a) * math.exp(-isi / cfg.tau_d_ms)
            u_plus = (u_a + cfg.u_baseline * (1.0 - u_a)) if fac else cfg.u_baseline
            q_analytic = u_plus * x_a
            x_a = x_a - q_analytic
            u_a = u_plus
            q_sim = syn.on_presynaptic_spike(0, t_sp)
            max_err = max(max_err, abs(q_sim - q_analytic))
    return {"id": "S-01", "name": "tm_pulse_train_analytic", "max_err": max_err, "passed": max_err < 1e-12}


def run_s02_stp_recovery_analytic() -> Dict[str, Any]:
    cfg = SynapseConfig(u_baseline=0.4, tau_d_ms=150.0, tau_f_ms=80.0, facilitation_enabled=True)
    syn = DynamicSynapseV1(cfg, SolverConfig(dt_ms=0.1))
    syn.on_presynaptic_spike(0, 0.0)
    u0, x0 = float(syn.u[0]), float(syn.x[0])
    dt_rec = 125.0
    u_sim, x_sim = syn.decay_stp_to(dt_rec)
    u_ana = cfg.u_baseline + (u0 - cfg.u_baseline) * math.exp(-dt_rec / cfg.tau_f_ms)
    x_ana = 1.0 - (1.0 - x0) * math.exp(-dt_rec / cfg.tau_d_ms)
    err = max(abs(float(u_sim[0]) - u_ana), abs(float(x_sim[0]) - x_ana))
    return {"id": "S-02", "name": "stp_recovery_analytic", "max_err": err, "passed": err < 1e-12}


def run_s03_delay_and_simultaneous_ordering() -> Dict[str, Any]:
    min_delay_raised = False
    try:
        DynamicSynapseV1(SynapseConfig(delay_ms=0.05), SolverConfig(dt_ms=0.1))
    except ValueError:
        min_delay_raised = True

    cfg = SynapseConfig(g_bar_nS=2.0, delay_ms=1.5, u_baseline=0.5, facilitation_enabled=False, tau_decay_ms=5.0, w_init=1.0)
    syn = DynamicSynapseV1(cfg, SolverConfig(dt_ms=0.1), num_synapses=2)
    syn.step(pre_spikes=torch.tensor([True, True]))
    syn.set_weights(torch.tensor([4.0, 4.0], dtype=torch.float64))
    g_before = syn.step()
    for _ in range(14):
        g_arr = syn.step()
    ok = min_delay_raised and (float(g_before.max()) == 0.0) and abs(float(g_arr[0]) - 1.0) < 1e-9 and abs(float(g_arr[1]) - 1.0) < 1e-9
    return {"id": "S-03", "name": "delay_simultaneous_and_weight_capture", "g_arrival_nS": [float(g_arr[0]), float(g_arr[1])], "passed": ok}


def run_s04_receptor_kernel_analytic() -> Dict[str, Any]:
    c1 = SynapseConfig(g_bar_nS=1.0, delay_ms=0.1, u_baseline=1.0, facilitation_enabled=False, tau_decay_ms=10.0, tau_rise_ms=0.0, w_init=1.0)
    s1 = DynamicSynapseV1(c1, SolverConfig(dt_ms=0.1))
    s1.on_presynaptic_spike(0, 0.0)
    for _ in range(51):
        g1 = s1.step()
    err1 = abs(float(g1[0]) - math.exp(-5.0 / 10.0))

    c2 = SynapseConfig(g_bar_nS=1.0, delay_ms=0.1, u_baseline=1.0, facilitation_enabled=False, tau_decay_ms=80.0, tau_rise_ms=2.0, w_init=1.0)
    s2 = DynamicSynapseV1(c2, SolverConfig(dt_ms=0.05))
    s2.on_presynaptic_spike(0, 0.0)
    peak = 0.0
    for _ in range(400):
        g2 = s2.step()
        peak = max(peak, float(g2[0]))
    err_peak = abs(peak - 1.0)
    return {"id": "S-04", "name": "receptor_kernel_analytic", "single_exp_err": err1, "biexp_peak_err": err_peak, "passed": (err1 < 1e-12 and err_peak < 1e-4)}


def run_s05_nmda_block_curve() -> Dict[str, Any]:
    vs = torch.tensor([-70.0, -40.0, 0.0, 40.0], dtype=torch.float64)
    b = nmda_mg_block(vs, mg_mM=1.0)
    b_ana = torch.tensor([1.0 / (1.0 + (1.0 / 3.57) * math.exp(-0.062 * float(v))) for v in vs], dtype=torch.float64)
    err = float(torch.max(torch.abs(b - b_ana)).item())
    b0 = nmda_mg_block(vs, mg_mM=0.0)
    ok = (err < 1e-14) and bool(torch.all(b[1:] > b[:-1])) and bool(torch.allclose(b0, torch.ones_like(b0)))
    return {"id": "S-05", "name": "nmda_jahr_stevens_block", "max_err": err, "B_values": [round(float(x), 5) for x in b], "passed": ok}


def run_s06_conductance_shunting() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2, e_gaba_a_mV=-71.0)
    n_rest = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    g_gaba = torch.tensor([[0.0, 0.0, 20.0, 0.0]], dtype=torch.float64)
    for _ in range(100):
        v_rest = n_rest.step(g_gaba_a_nS=g_gaba, adex_enabled=False).v_mV[0, 2].item()

    n_exc = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    n_shunt = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1))
    i_exc = torch.tensor([[0.0, 0.0, 100.0, 0.0]], dtype=torch.float64)
    for _ in range(150):
        v_exc = n_exc.step(i_ext_pA=i_exc, adex_enabled=False).v_mV[0, 2].item()
        v_shunt = n_shunt.step(i_ext_pA=i_exc, g_gaba_a_nS=g_gaba, adex_enabled=False).v_mV[0, 2].item()

    ok = (abs(v_rest - cfg.e_leak_mV) < 1e-12) and (v_shunt < v_exc - 2.0) and (v_shunt > cfg.e_leak_mV)
    return {"id": "S-06", "name": "conductance_shunting", "v_rest_shunt": v_rest, "v_exc": v_exc, "v_shunt": v_shunt, "passed": ok}


def run_s07_weight_placement_ppr_invariance() -> Dict[str, Any]:
    pprs = []
    peaks1 = []
    for w_val in (0.5, 2.0, 4.0):
        cfg = SynapseConfig(g_bar_nS=1.5, delay_ms=1.0, u_baseline=0.35, tau_d_ms=200.0, tau_f_ms=80.0, w_init=w_val)
        syn = DynamicSynapseV1(cfg, SolverConfig(dt_ms=0.1))
        q1 = syn.on_presynaptic_spike(0, 0.0)
        q2 = syn.on_presynaptic_spike(0, 20.0)
        pprs.append(q2 / q1)
        peaks1.append(cfg.g_bar_nS * w_val * q1)
    ppr_diff = max(pprs) - min(pprs)
    linear_scale = abs((peaks1[2] / peaks1[0]) - (4.0 / 0.5))
    return {"id": "S-07", "name": "weight_placement_ppr_invariance", "ppr_diff": ppr_diff, "linear_scale_err": linear_scale, "passed": (ppr_diff < 1e-14 and linear_scale < 1e-14)}


def run_l01_eligibility_decay_and_stp_independence() -> Dict[str, Any]:
    scfg = SynapseConfig(u_baseline=0.4, w_init=1.0)
    syn = DynamicSynapseV1(scfg, SolverConfig(dt_ms=0.1))
    pcfg = PlasticityConfig(enabled=True, tau_pre_ms=20.0, tau_post_ms=20.0, tau_e_ms=100.0, a_plus=0.1, a_minus=0.05, eta=0.5)
    stdp = ThreeFactorSTDP(pcfg)
    u0, x0 = syn.u.clone(), syn.x.clone()

    stdp.on_pre_spikes(torch.tensor([True]))
    stdp.step_decay(10.0)
    stdp.on_post_spikes(torch.tensor([True]))
    e_after_pair = float(stdp.e[0])
    stdp.step_decay(50.0)
    e_decayed = float(stdp.e[0])
    expected = (0.1 * math.exp(-10.0 / 20.0)) * math.exp(-50.0 / 100.0)
    err = abs(e_decayed - expected)
    new_w = stdp.apply_modulator(syn.w, delta=1.0)
    syn.set_weights(new_w)
    stp_unchanged = bool(torch.equal(syn.u, u0) and torch.equal(syn.x, x0))
    return {"id": "L-01", "name": "eligibility_decay_and_stp_independence", "decay_err": err, "stp_unchanged": stp_unchanged, "passed": (err < 1e-12 and stp_unchanged and e_after_pair > 0.0)}


def run_l02_weight_bounds() -> Dict[str, Any]:
    pcfg = PlasticityConfig(enabled=True, a_plus=1.0, eta=10.0, w_min=0.0, w_max=3.0)
    stdp = ThreeFactorSTDP(pcfg)
    stdp.on_pre_spikes(torch.tensor([True]))
    stdp.on_post_spikes(torch.tensor([True]))
    w_hi = stdp.apply_modulator(torch.tensor([1.0], dtype=torch.float64), delta=+100.0)
    w_lo = stdp.apply_modulator(torch.tensor([1.0], dtype=torch.float64), delta=-100.0)
    ok = abs(float(w_hi[0]) - 3.0) < 1e-12 and abs(float(w_lo[0]) - 0.0) < 1e-12
    return {"id": "L-02", "name": "weight_bounds", "w_hi": float(w_hi[0]), "w_lo": float(w_lo[0]), "passed": ok}


def run_g01_surrogate_gradient() -> Dict[str, Any]:
    v = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float64, requires_grad=True)
    s = surrogate_spike(v, beta=2.0)
    loss = s.sum()
    loss.backward()
    ok_fwd = bool(torch.equal(s.detach(), torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)))
    ok_grad = (v.grad is not None) and bool(torch.all(torch.isfinite(v.grad))) and bool(torch.all(v.grad > 0.0))
    return {"id": "G-01", "name": "surrogate_gradient_check", "grads": [round(float(x), 6) for x in v.grad], "passed": (ok_fwd and ok_grad)}


def run_x01_determinism_cpu_vs_cuda() -> Dict[str, Any]:
    cfg = NeuronConfig(num_dendrites=2)
    i_t = torch.tensor([[100.0, 50.0, 500.0, 0.0]], dtype=torch.float64)

    def _run(dev: str) -> np.ndarray:
        n = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1), device=dev)
        it = i_t.to(dev)
        for _ in range(300):
            out = n.step(i_ext_pA=it, adex_enabled=True)
        return out.v_mV[0].detach().cpu().numpy()

    v_cpu_1 = _run("cpu")
    v_cpu_2 = _run("cpu")
    cpu_det_err = float(np.max(np.abs(v_cpu_1 - v_cpu_2)))
    cuda_avail = torch.cuda.is_available()
    cuda_err = None
    if cuda_avail:
        v_cuda = _run("cuda")
        cuda_err = float(np.max(np.abs(v_cpu_1 - v_cuda)))
    ok = (cpu_det_err == 0.0) and (cuda_err is None or cuda_err < 1e-10)
    return {
        "id": "X-01", "name": "determinism_cpu_vs_cuda",
        "cpu_repeat_err": cpu_det_err, "cuda_available": cuda_avail, "cpu_vs_cuda_err_mV": cuda_err,
        "passed": ok,
    }


ALL_TESTS = [
    run_n01_rest_stability, run_n02_sign_convention, run_n03_passive_cable_steady_state,
    run_n04_axial_current_conservation, run_n05_dt_convergence, run_n06_adex_fi_and_boundedness,
    run_n07_reset_and_refractory, run_n08_inhibition_location_and_egaba,
    run_s01_tm_pulse_train_analytic, run_s02_stp_recovery_analytic, run_s03_delay_and_simultaneous_ordering,
    run_s04_receptor_kernel_analytic, run_s05_nmda_block_curve, run_s06_conductance_shunting,
    run_s07_weight_placement_ppr_invariance, run_l01_eligibility_decay_and_stp_independence,
    run_l02_weight_bounds, run_g01_surrogate_gradient, run_x01_determinism_cpu_vs_cuda,
]


@pytest.mark.parametrize("test_fn", ALL_TESTS, ids=[fn.__name__ for fn in ALL_TESTS])
def test_stage_c_numerical_gate(test_fn):
    res = test_fn()
    assert res["passed"], f"Stress test {res['id']} ({res['name']}) failed: {res}"


def generate_report(out_dir: Path) -> Dict[str, Any]:
    results = [fn() for fn in ALL_TESTS]
    passed = sum(1 for r in results if r["passed"])
    report = {
        "suite": "Stage C - 19-Test Numerical Stress Suite",
        "version": "v0.4.0",
        "total_tests": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "gate_passed": passed == len(results) == 19,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "STAGE_C_STRESS_SUITE_REPORT.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    bt = chr(96)
    lines = [
        f"# Stage C — 19-Test Numerical Stress Suite Report ({bt}v0.4.0{bt})",
        "",
        f"**Gate Status:** {'PASS (19/19)' if report['gate_passed'] else f'FAIL ({passed}/19)'}",
        f"**Hardware:** {bt}{report['device_name']}{bt} (CUDA available: {bt}{report['cuda_available']}{bt})",
        "",
        "| ID | Test | Status | Key Measured Metric |",
        "|---|---|---|---|",
    ]
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        metrics = {k: v for k, v in r.items() if k not in ("id", "name", "passed")}
        lines.append(f"| {r['id']} | {bt}{r['name']}{bt} | **{status}** | {bt}{json.dumps(metrics)}{bt} |")
    (out_dir / "STAGE_C_STRESS_SUITE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    rep = generate_report(root / "docs" / "validation")
    print(f"STAGE_C_GATE|{rep['passed']}/{rep['total_tests']}|PASSED={rep['gate_passed']}")
    for r in rep["results"]:
        if r["id"] in ("N-05", "N-06", "X-01") or not r["passed"]:
            print(" ", r["id"], json.dumps(r))
    raise SystemExit(0 if rep["gate_passed"] else 1)
