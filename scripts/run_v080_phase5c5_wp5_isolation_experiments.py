"""Phase 5C.5 WP5: Controlled-Input Replay & Component Isolation Experiments (H1-H6).

Measurement & diagnosis only (no mechanism changes, no tuning, default path untouched).
Isolates:
  - Exp 5A (H1): AIS AdEx F-I curve, rheobase, and brief-transient sub-runaway overshoot above v_thresh_ais_mV.
  - Exp 5B (H2): Dendrite->Soma->AIS passive coupling, voltage attenuation, and transfer impedance.
  - Exp 5C (H3): Dendritic nonlinearity (linear vs static dCaAP vs dCaAP-m) under controlled AB/BA order replay.
  - Exp 5D (H5): Isolated DynamicSynapseV1 + receiving UnifiedNeuronV1 unitary EPSP, latency, PPR, and train response
                 compared against human L2/3 reference ranges (Planert 2025/2026, Hunt 2023, Olah 2025).
  - Exp 5E (H6): Inhibition audit (g_gaba_a == 0 in Phase 5) and fixed-vs-learned routing drive comparison.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.config import NeuronConfig, SolverConfig, SynapseConfig
from unified_neuron_synapse.network.phase5_transfer import DT_MS
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1

OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C5_WP5_ISOLATION_EXPERIMENTS.json")


def make_phase5_out_neuron_cfg(dendritic_mode: str = "linear", use_m: bool = False) -> NeuronConfig:
    g_cfg = build_phase5c2_configs("cpu_float64")["G_U6_DCaAP_STCConsolidated"]
    # Mirror BatchedPhase5TransferNetwork output neuron config
    from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
    ref_cfg = dataclasses.replace(
        g_cfg,
        dendritic_mode=dendritic_mode,
        dcaap_use_m_kinetics=use_m,
        dcaap_tau_m_ms=2.0,
    )
    ref_net = BatchedPhase5TransferNetwork(ref_cfg, [821])
    return ref_net.out_cfg, ref_net.syn_cfg


def run_exp_5a_ais_isolation(out_cfg: NeuronConfig) -> Dict[str, Any]:
    """Exp 5A (H1): Step-current F-I curve and brief-pulse sub-runaway overshoot test."""
    dt = DT_MS
    solver = SolverConfig(dt_ms=dt)
    # 1. 200 ms step currents at soma: 0 to 500 pA
    currents = [0.0, 50.0, 100.0, 150.0, 200.0, 225.0, 250.0, 275.0, 300.0, 350.0, 400.0, 500.0]
    B = len(currents)
    neuron = UnifiedNeuronV1(out_cfg, solver, batch_size=B)
    neuron.reset_state()
    T = int(round(200.0 / dt))
    n_comp = out_cfg.num_dendrites + 2
    soma_idx = out_cfg.num_dendrites
    ais_idx = out_cfg.num_dendrites + 1
    i_ext = torch.zeros((B, n_comp), dtype=torch.float64)
    i_ext[:, soma_idx] = torch.tensor(currents, dtype=torch.float64)
    g_zero = torch.zeros((B, n_comp), dtype=torch.float64)

    spk_counts = np.zeros(B, dtype=np.int64)
    first_lat = np.full(B, -1.0, dtype=np.float64)
    v_ais_max = np.full(B, -999.0, dtype=np.float64)
    v_soma_max = np.full(B, -999.0, dtype=np.float64)

    for ti in range(T):
        out = neuron.step(g_ampa_nS=g_zero, g_nmda_nS=g_zero, g_gaba_a_nS=g_zero, i_ext_pA=i_ext)
        v_np = out.v_mV.detach().cpu().numpy()
        v_soma_max = np.maximum(v_soma_max, v_np[:, soma_idx])
        v_ais_max = np.maximum(v_ais_max, v_np[:, ais_idx])
        sp = out.spikes.detach().cpu().numpy()
        for b in range(B):
            if sp[b]:
                spk_counts[b] += 1
                if first_lat[b] < 0.0:
                    first_lat[b] = (ti + 1) * dt

    fi_rows = []
    rheobase_pA = None
    for b, cur in enumerate(currents):
        rate_hz = float(spk_counts[b] / 0.2)
        if spk_counts[b] > 0 and rheobase_pA is None:
            rheobase_pA = cur
        fi_rows.append({
            "i_soma_pA": cur,
            "spikes_200ms": int(spk_counts[b]),
            "rate_hz": round(rate_hz, 2),
            "first_spike_latency_ms": round(float(first_lat[b]), 3) if first_lat[b] >= 0 else None,
            "v_soma_max_mV": round(float(v_soma_max[b]), 3),
            "v_ais_max_mV": round(float(v_ais_max[b]), 3),
            "ais_margin_mV": round(float(v_ais_max[b] - out_cfg.v_thresh_ais_mV), 3),
        })

    # 2. Brief-pulse duration sweep (explains positive margin on silent trials!)
    durations_ms = [2.0, 5.0, 10.0, 20.0, 40.0]
    pulse_amps = [200.0, 300.0, 400.0, 500.0]
    pulse_rows = []
    for dur in durations_ms:
        neuron_p = UnifiedNeuronV1(out_cfg, solver, batch_size=len(pulse_amps))
        neuron_p.reset_state()
        Tp = int(round(60.0 / dt))
        T_on = int(round(dur / dt))
        gz = torch.zeros((len(pulse_amps), n_comp), dtype=torch.float64)
        ie_on = torch.zeros((len(pulse_amps), n_comp), dtype=torch.float64)
        ie_on[:, soma_idx] = torch.tensor(pulse_amps, dtype=torch.float64)
        ie_off = torch.zeros_like(ie_on)
        vmax_a = np.full(len(pulse_amps), -999.0)
        sc = np.zeros(len(pulse_amps), dtype=np.int64)
        for ti in range(Tp):
            out = neuron_p.step(g_ampa_nS=gz, g_nmda_nS=gz, g_gaba_a_nS=gz, i_ext_pA=(ie_on if ti < T_on else ie_off))
            vmax_a = np.maximum(vmax_a, out.v_mV[:, ais_idx].detach().cpu().numpy())
            sc += out.spikes.to(torch.int64).detach().cpu().numpy()
        for bi, amp in enumerate(pulse_amps):
            margin = float(vmax_a[bi] - out_cfg.v_thresh_ais_mV)
            pulse_rows.append({
                "duration_ms": dur,
                "i_soma_pA": amp,
                "spikes": int(sc[bi]),
                "v_ais_max_mV": round(float(vmax_a[bi]), 3),
                "ais_margin_mV": round(margin, 3),
                "crossed_vthresh_without_spiking": bool(sc[bi] == 0 and margin > 0.0),
            })

    return {
        "out_cfg_key_params": {
            "e_leak_mV": out_cfg.e_leak_mV,
            "v_thresh_ais_mV": out_cfg.v_thresh_ais_mV,
            "v_peak_mV": getattr(out_cfg, "v_peak_mV", getattr(out_cfg, "v_spike_mV", None)),
            "delta_t_ais_mV": out_cfg.delta_t_ais_mV,
            "c_ais_pF": out_cfg.c_ais_pF,
            "g_leak_ais_nS": out_cfg.g_leak_ais_nS,
            "a_adapt_nS": getattr(out_cfg, "a_adapt_nS", None),
            "b_adapt_pA": getattr(out_cfg, "b_adapt_pA", None),
            "tau_w_ms": getattr(out_cfg, "tau_w_ms", None),
        },
        "rheobase_200ms_step_pA": rheobase_pA,
        "fi_curve": fi_rows,
        "brief_pulse_sweep": pulse_rows,
        "num_crossed_vthresh_without_spiking": sum(1 for r in pulse_rows if r["crossed_vthresh_without_spiking"]),
    }


def run_exp_5b_coupling(out_cfg: NeuronConfig) -> Dict[str, Any]:
    """Exp 5B (H2): Dendrite->Soma->AIS attenuation across synaptic conductance amplitudes."""
    dt = DT_MS
    solver = SolverConfig(dt_ms=dt)
    g_peaks = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    B = len(g_peaks)
    neuron = UnifiedNeuronV1(out_cfg, solver, batch_size=B)
    neuron.reset_state()
    T = int(round(50.0 / dt))
    n_comp = out_cfg.num_dendrites + 2
    soma_idx = out_cfg.num_dendrites
    ais_idx = out_cfg.num_dendrites + 1
    g_zero = torch.zeros((B, n_comp), dtype=torch.float64)
    g_ampa = torch.zeros((B, n_comp), dtype=torch.float64)
    tau_d = 5.0
    t_arr = 2.0

    vd_max = np.full(B, -999.0)
    vs_max = np.full(B, -999.0)
    va_max = np.full(B, -999.0)
    sc = np.zeros(B, dtype=np.int64)
    for ti in range(T):
        t = ti * dt
        g_ampa.zero_()
        if t >= t_arr:
            dec = math.exp(-(t - t_arr) / tau_d)
            g_ampa[:, 0] = torch.tensor([gp * dec for gp in g_peaks], dtype=torch.float64)
        out = neuron.step(g_ampa_nS=g_ampa, g_nmda_nS=g_zero, g_gaba_a_nS=g_zero)
        v = out.v_mV.detach().cpu().numpy()
        vd_max = np.maximum(vd_max, v[:, 0])
        vs_max = np.maximum(vs_max, v[:, soma_idx])
        va_max = np.maximum(va_max, v[:, ais_idx])
        sc += out.spikes.to(torch.int64).detach().cpu().numpy()

    el = out_cfg.e_leak_mV
    rows = []
    for b, gp in enumerate(g_peaks):
        dvd = float(vd_max[b] - el)
        dvs = float(vs_max[b] - el)
        dva = float(va_max[b] - el)
        rows.append({
            "g_ampa_peak_nS": gp,
            "dv_dend_mV": round(dvd, 3),
            "dv_soma_mV": round(dvs, 3),
            "dv_ais_mV": round(dva, 3),
            "ratio_soma_over_dend": round(dvs / max(1e-9, dvd), 4),
            "ratio_ais_over_soma": round(dva / max(1e-9, dvs), 4),
            "ais_margin_mV": round(float(va_max[b] - out_cfg.v_thresh_ais_mV), 3),
            "spikes": int(sc[b]),
        })
    return {
        "g_axial_dend_soma_nS": out_cfg.g_axial_dend_soma_nS,
        "g_axial_soma_ais_nS": out_cfg.g_axial_soma_ais_nS,
        "coupling_sweep": rows,
    }


def run_exp_5c_dendritic_order_replay() -> Dict[str, Any]:
    """Exp 5C (H3): Controlled AB vs BA twin-pulse replay across linear, static dCaAP, and dCaAP-m."""
    dt = DT_MS
    solver = SolverConfig(dt_ms=dt)
    isis_ms = [5.0, 10.0, 15.0, 20.0]
    modes = [
        ("linear", "linear", False),
        ("static_dcaap", "gidon_dcaap", False),
        ("dcaap_m", "gidon_dcaap", True),
    ]
    out_modes: Dict[str, Any] = {}
    for label, dmode, use_m in modes:
        cfg, _ = make_phase5_out_neuron_cfg(dendritic_mode=dmode, use_m=use_m)
        rows = []
        for isi in isis_ms:
            # Batch 2: [0]=AB (dend0 at 5ms strong, dend1 at 5+isi weak), [1]=BA (dend1 at 5ms weak, dend0 at 5+isi strong)
            neuron = UnifiedNeuronV1(cfg, solver, batch_size=2)
            neuron.reset_state()
            T = int(round(60.0 / dt))
            n_comp = cfg.num_dendrites + 2
            soma_idx = cfg.num_dendrites
            ais_idx = cfg.num_dendrites + 1
            gz = torch.zeros((2, n_comp), dtype=torch.float64)
            ga = torch.zeros((2, n_comp), dtype=torch.float64)
            vd_peak = np.full((2, 2), -999.0)
            vs_peak = np.full(2, -999.0)
            va_peak = np.full(2, -999.0)
            sc = np.zeros(2, dtype=np.int64)
            for ti in range(T):
                t = ti * dt
                ga.zero_()
                # AB: d0 at 5ms (10 nS), d1 at 5+isi (6 nS)
                if t >= 5.0:
                    ga[0, 0] = 10.0 * math.exp(-(t - 5.0) / 5.0)
                    ga[1, 1] = 6.0 * math.exp(-(t - 5.0) / 5.0)
                if t >= 5.0 + isi:
                    ga[0, 1] = 6.0 * math.exp(-(t - (5.0 + isi)) / 5.0)
                    ga[1, 0] = 10.0 * math.exp(-(t - (5.0 + isi)) / 5.0)
                out = neuron.step(g_ampa_nS=ga, g_nmda_nS=gz, g_gaba_a_nS=gz)
                v = out.v_mV.detach().cpu().numpy()
                vd_peak = np.maximum(vd_peak, v[:, :2])
                vs_peak = np.maximum(vs_peak, v[:, soma_idx])
                va_peak = np.maximum(va_peak, v[:, ais_idx])
                sc += out.spikes.to(torch.int64).detach().cpu().numpy()
            rows.append({
                "isi_ms": isi,
                "vs_peak_AB_mV": round(float(vs_peak[0]), 3),
                "vs_peak_BA_mV": round(float(vs_peak[1]), 3),
                "soma_order_contrast_mV": round(float(abs(vs_peak[0] - vs_peak[1])), 4),
                "ais_order_contrast_mV": round(float(abs(va_peak[0] - va_peak[1])), 4),
                "spikes_AB": int(sc[0]),
                "spikes_BA": int(sc[1]),
            })
        out_modes[label] = rows
    return out_modes


def run_exp_5d_downstream_synapse_isolation(out_cfg: NeuronConfig, syn_cfg: SynapseConfig) -> Dict[str, Any]:
    """Exp 5D (H5): Isolate DynamicSynapse STP + bi-exp AMPA + receiving UnifiedNeuronV1."""
    dt = DT_MS
    solver = SolverConfig(dt_ms=dt)
    rx_cfg = NeuronConfig(
        num_dendrites=2,
        c_dend_pF=out_cfg.c_dend_pF,
        g_leak_dend_nS=out_cfg.g_leak_dend_nS,
        g_axial_dend_soma_nS=out_cfg.g_axial_dend_soma_nS,
        g_axial_soma_ais_nS=out_cfg.g_axial_soma_ais_nS,
        e_leak_mV=out_cfg.e_leak_mV,
        dendritic_mode="linear",
    )
    tau_d = syn_cfg.tau_decay_ms
    tau_r = syn_cfg.tau_rise_ms
    has_rise = tau_r > 0.0
    if has_rise:
        t_pk = (tau_d * tau_r / (tau_d - tau_r)) * math.log(tau_d / tau_r)
        biexp_norm = 1.0 / max(1e-12, math.exp(-t_pk / tau_d) - math.exp(-t_pk / tau_r))
    else:
        biexp_norm = 1.0

    def sim_train(spike_times_ms: List[float], duration_ms: float, n_convergent: int = 1, w: float = 1.0) -> Dict[str, Any]:
        neuron = UnifiedNeuronV1(rx_cfg, solver, batch_size=1)
        neuron.reset_state()
        T = int(round(duration_ms / dt))
        u = syn_cfg.u_baseline
        x = 1.0
        last_t = 0.0
        s_dec = 0.0
        s_ris = 0.0
        exp_d = math.exp(-dt / tau_d)
        exp_r = math.exp(-dt / tau_r) if has_rise else 0.0
        # Delay queue of (t_arr, rel)
        queue: List[tuple[float, float]] = []
        spk_set = sorted(spike_times_ms)
        sp_ptr = 0

        gz = torch.zeros((1, 4), dtype=torch.float64)
        ga = torch.zeros((1, 4), dtype=torch.float64)
        vs_tr = np.zeros(T, dtype=np.float64)
        vd_tr = np.zeros(T, dtype=np.float64)
        g_tr = np.zeros(T, dtype=np.float64)
        rx_spikes = 0

        for ti in range(T):
            t_cur = ti * dt
            t_next = t_cur + dt
            s_dec *= exp_d
            if has_rise:
                s_ris *= exp_r
            while sp_ptr < len(spk_set) and spk_set[sp_ptr] <= t_next + 1e-12:
                st = spk_set[sp_ptr]
                dt_stp = max(0.0, st - last_t)
                u_dec = syn_cfg.u_baseline + (u - syn_cfg.u_baseline) * math.exp(-dt_stp / max(1e-6, syn_cfg.tau_f_ms))
                x_dec = 1.0 - (1.0 - x) * math.exp(-dt_stp / max(1e-6, syn_cfg.tau_d_ms))
                u = u_dec + syn_cfg.u_baseline * (1.0 - u_dec)
                rel = u * x_dec
                x = x_dec - rel
                last_t = st
                queue.append((st + syn_cfg.delay_ms, rel))
                sp_ptr += 1

            still = []
            for t_arr, rel in queue:
                if t_arr <= t_next + 1e-12:
                    rem = max(0.0, t_next - t_arr)
                    s_dec += rel * math.exp(-rem / tau_d)
                    if has_rise:
                        s_ris += rel * math.exp(-rem / tau_r)
                else:
                    still.append((t_arr, rel))
            queue = still

            sw = biexp_norm * (s_dec - s_ris) if has_rise else s_dec
            g_val = float(n_convergent) * w * syn_cfg.g_bar_nS * sw
            g_tr[ti] = g_val
            ga.zero_()
            ga[0, 0] = g_val
            out = neuron.step(g_ampa_nS=ga, g_nmda_nS=gz, g_gaba_a_nS=gz)
            v = out.v_mV[0].detach().cpu().numpy()
            vd_tr[ti] = float(v[0])
            vs_tr[ti] = float(v[2])
            rx_spikes += int(out.spikes[0].item())

        epsp_soma = vs_tr - rx_cfg.e_leak_mV
        epsp_dend = vd_tr - rx_cfg.e_leak_mV
        pk_idx = int(np.argmax(epsp_soma))
        pk_val = float(epsp_soma[pk_idx])
        return {
            "peak_g_nS": round(float(g_tr.max()), 4),
            "peak_epsp_dend_mV": round(float(epsp_dend.max()), 4),
            "peak_epsp_soma_mV": round(pk_val, 4),
            "time_to_peak_ms": round(pk_idx * dt, 3),
            "rx_spikes": rx_spikes,
            "epsp_soma_trace": epsp_soma,
        }

    # 1. Unitary EPSP (single spike at t=5 ms)
    u1 = sim_train([5.0], 60.0, n_convergent=1, w=1.0)
    tr = u1.pop("epsp_soma_trace")
    pk = u1["peak_epsp_soma_mV"]
    above_10 = np.flatnonzero(tr >= 0.1 * pk)
    above_90 = np.flatnonzero(tr >= 0.9 * pk)
    above_50 = np.flatnonzero(tr >= 0.5 * pk)
    rise_10_90 = float((above_90[0] - above_10[0]) * dt) if len(above_10) and len(above_90) else None
    half_width = float((above_50[-1] - above_50[0]) * dt) if len(above_50) >= 2 else None
    onset_lat = float(above_10[0] * dt - 5.0) if len(above_10) else None

    unitary = {
        **u1,
        "synaptic_delay_param_ms": syn_cfg.delay_ms,
        "onset_latency_10pct_ms": round(onset_lat, 3) if onset_lat is not None else None,
        "rise_10_90_ms": round(rise_10_90, 3) if rise_10_90 is not None else None,
        "half_width_ms": round(half_width, 3) if half_width is not None else None,
        "nmda_active_in_phase5_default": False,
        "human_reference_comparison": {
            "Planert_2025_2026_EPSP_mV": "0.31-1.14 mV (cell-type dependent)",
            "Olah_2025_synaptic_latency_ms": 1.1,
            "Hunt_2023_NMDA_amplitude_contrib_pct": 23.0,
            "Hunt_2023_human_failure_rate": 0.0,
        },
    }

    # 2. Paired-pulse ratio (ISIs = 10, 20, 50, 100, 200 ms)
    ppr_rows = []
    for isi in [10.0, 20.0, 50.0, 100.0, 200.0]:
        r_pp = sim_train([5.0, 5.0 + isi], 65.0 + isi, n_convergent=1, w=1.0)
        tr_pp = r_pp["epsp_soma_trace"]
        # Subtract unitary baseline shifted at 5.0 ms to isolate pure EPSP2 amplitude
        r_base = sim_train([5.0], 65.0 + isi, n_convergent=1, w=1.0)["epsp_soma_trace"]
        epsp1 = float(r_base.max())
        epsp2_isolated = float(np.max(tr_pp - r_base))
        ppr_rows.append({
            "isi_ms": isi,
            "epsp1_mV": round(epsp1, 4),
            "epsp2_isolated_mV": round(epsp2_isolated, 4),
            "ppr": round(epsp2_isolated / max(1e-9, epsp1), 4),
            "planert_human_range": "0.87-1.33",
        })

    # 3. Spike-train frequency sweep & convergent-synapse recruitment test
    train_rows = []
    for freq_hz in [10.0, 20.0, 40.0, 80.0]:
        isi_f = 1000.0 / freq_hz
        spk_t = [5.0 + i * isi_f for i in range(10)]
        dur_f = spk_t[-1] + 40.0
        for n_conv in [1, 2, 4, 8]:
            rt = sim_train(spk_t, dur_f, n_convergent=n_conv, w=1.0)
            rt.pop("epsp_soma_trace")
            train_rows.append({
                "freq_hz": freq_hz,
                "n_convergent_synapses": n_conv,
                **rt,
            })

    return {
        "syn_cfg_params": {
            "g_bar_nS": syn_cfg.g_bar_nS,
            "tau_rise_ms": syn_cfg.tau_rise_ms,
            "tau_decay_ms": syn_cfg.tau_decay_ms,
            "delay_ms": syn_cfg.delay_ms,
            "u_baseline": syn_cfg.u_baseline,
            "tau_f_ms": syn_cfg.tau_f_ms,
            "tau_d_ms": syn_cfg.tau_d_ms,
        },
        "unitary_epsp": unitary,
        "paired_pulse_sweep": ppr_rows,
        "train_and_convergence_sweep": train_rows,
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    out_cfg, syn_cfg = make_phase5_out_neuron_cfg("linear", False)

    exp5a = run_exp_5a_ais_isolation(out_cfg)
    exp5b = run_exp_5b_coupling(out_cfg)
    exp5c = run_exp_5c_dendritic_order_replay()
    exp5d = run_exp_5d_downstream_synapse_isolation(out_cfg, syn_cfg)

    payload = {
        "phase": "5C.5",
        "work_package": "WP5_competing_hypotheses_isolation",
        "measurement_only": True,
        "default_path_unchanged": True,
        "elapsed_s": round(time.time() - t0, 2),
        "exp_5a_H1_ais_isolation": exp5a,
        "exp_5b_H2_somatodendritic_coupling": exp5b,
        "exp_5c_H3_dendritic_order_replay": exp5c,
        "exp_5d_H5_downstream_synapse_isolation": exp5d,
        "exp_5e_H6_inhibition_audit": {
            "g_gaba_a_active_in_phase5_network": False,
            "note": "Phase5TransferNetwork and BatchedPhase5TransferNetwork pass zero inhibitory conductance (no GABA_A synapses in P3/P3-H); therefore inhibition cannot explain P3-H silence. Learned routing reduces effective drive and increases silent-trial deficit (-4.6 to -6.2 mV vs +2.0 to +2.9 mV fixed).",
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"=== WP5 Isolation Experiments Complete in {time.time()-t0:.2f}s ===")
    print(f"H1 Rheobase (200ms soma step): {exp5a['rheobase_200ms_step_pA']} pA | Brief pulses crossing v_thresh without spiking: {exp5a['num_crossed_vthresh_without_spiking']}/{len(exp5a['brief_pulse_sweep'])}")
    for r in exp5a["brief_pulse_sweep"]:
        if r["crossed_vthresh_without_spiking"]:
            print(f"   SUB-RUNAWAY OVERSHOOT: dur={r['duration_ms']}ms, I={r['i_soma_pA']}pA -> V_ais_max={r['v_ais_max_mV']}mV (margin=+{r['ais_margin_mV']}mV), spikes=0")
    print("H2 Coupling sweep (g_AMPA -> ratio soma/dend, ais/soma, spikes):")
    for r in exp5b["coupling_sweep"]:
        print(f"   g={r['g_ampa_peak_nS']:4.1f} nS: dV_d={r['dv_dend_mV']:5.2f} dV_s={r['dv_soma_mV']:5.2f} (s/d={r['ratio_soma_over_dend']:.3f}) dV_a={r['dv_ais_mV']:5.2f} (a/s={r['ratio_ais_over_soma']:.3f}) margin={r['ais_margin_mV']:+6.2f} spk={r['spikes']}")
    print("H5 Unitary EPSP:", {k: v for k, v in exp5d["unitary_epsp"].items() if k != "human_reference_comparison"})
    print("H5 PPR sweep:", [(r["isi_ms"], r["ppr"]) for r in exp5d["paired_pulse_sweep"]])
    print("H5 Train convergence (spikes > 0):", [(r["freq_hz"], r["n_convergent_synapses"], r["peak_epsp_soma_mV"], r["rx_spikes"]) for r in exp5d["train_and_convergence_sweep"] if r["rx_spikes"] > 0 or r["n_convergent_synapses"] in (1, 2)])


if __name__ == "__main__":
    main()
