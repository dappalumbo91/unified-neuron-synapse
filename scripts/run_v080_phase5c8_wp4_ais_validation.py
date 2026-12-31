"""Phase 5C.8 WP4: Minimal Sodium AIS Biophysical Validation vs AdEx Comparator.

Uses controlled somatic current-injection and dendritic synaptic-drive protocols on the
exact engine UnifiedNeuronV1 (cpu_float64, dt=0.5 ms, minimal_na_substeps=10; plus fine
dt=0.05 ms waveform fidelity) to measure:
  1. Spike-initiation threshold (current step and synaptic drive)
  2. Dynamic threshold under different input histories (ramps 5/15/25 pA/ms & pre-holding)
  3. Maximum dV/dt (AIS and soma)
  4. Spike amplitude and width (peak, amplitude above threshold, half-width at AIS & soma)
  5. Initiation latency (vs current amplitude and synaptic conductance)
  6. Repetitive firing (f-I curve, 0-500 pA, 200 ms steps)
  7. Refractory and recovery behavior (paired-pulse ISI 2-50 ms)
  8. Adaptation (ISI ratio during 200 ms step & 20/50 Hz 5-pulse trains)
  9. Dendrite->soma->AIS propagation (attenuation ratio, peak delays)
 10. Dependence on input amplitude, duration (2-40 ms), synchrony (0-40 ms stagger),
     and temporal pattern (A->B vs B->A bursts, AMPA-only vs AMPA+NMDA)
 11. Independent Octave check of the open 5C.6 replay discrepancy
     (P3_TemporalSequence_OrderTransfer__linear_fix|label_0).

Separates reduced conductance-model mathematics from human NaV1.2/NaV1.6 claims.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1

OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C8_WP4_AIS_VALIDATION.json")
# Local Octave install and cross-check folder are machine-specific; set them through environment
# variables (UAN_OCTAVE_EXE, UAN_OCTAVE_DIR). If unset, the optional Octave replay check is skipped.
OCTAVE_EXE = Path(os.environ.get("UAN_OCTAVE_EXE", "__octave_cli_not_configured__"))
OCTAVE_DIR = Path(os.environ.get("UAN_OCTAVE_DIR", "__octave_crosscheck_dir_not_configured__"))


def make_neuron(spike_mode: str, dt_ms: float = 0.5, minimal_na_substeps: int = 10, adex_substeps: int = 4) -> UnifiedNeuronV1:
    ncfg = NeuronConfig(
        num_dendrites=4,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        spike_mode=spike_mode,
        minimal_na_substeps=minimal_na_substeps,
    )
    scfg = SolverConfig(dt_ms=dt_ms, adex_substeps=adex_substeps, dtype="float64")
    return UnifiedNeuronV1(ncfg, scfg, batch_size=1, device="cpu")


def analyze_waveform(v: np.ndarray, dt_ms: float, dvdt_thresh: float = 10.0) -> Dict[str, Any]:
    dvdt = np.diff(v) / dt_ms
    idx = np.flatnonzero(dvdt >= dvdt_thresh)
    if len(idx) == 0:
        return {"detected": False, "peak_mV": round(float(np.max(v)), 3), "max_dvdt_mV_ms": round(float(np.max(dvdt)), 3)}
    i0 = int(idx[0])
    v_th = float(v[i0])
    win_end = min(len(v), i0 + int(round(15.0 / dt_ms)) + 1)
    i_pk = i0 + int(np.argmax(v[i0:win_end]))
    v_pk = float(v[i_pk])
    amp = v_pk - v_th
    max_dvdt = float(np.max(dvdt[i0:max(i0 + 1, i_pk + 1)]))
    i_end_r = min(len(dvdt), i0 + 3)
    dv_span = float(v[i_end_r] - v[i0]) if i_end_r > i0 else 0.0
    rapidness = float((dvdt[min(i_end_r - 1, len(dvdt) - 1)] - dvdt[i0]) / dv_span) if abs(dv_span) > 1e-6 else float("nan")
    v_half = v_th + 0.5 * amp
    above = np.flatnonzero(v[i0:win_end] >= v_half)
    hw_ms = float((above[-1] - above[0] + 1) * dt_ms) if len(above) >= 2 else float(dt_ms)
    return {
        "detected": True,
        "t_thresh_ms": round(i0 * dt_ms, 3),
        "v_thresh_mV": round(v_th, 3),
        "peak_mV": round(v_pk, 3),
        "amplitude_mV": round(amp, 3),
        "max_dvdt_mV_ms": round(max_dvdt, 3),
        "onset_rapidness_per_ms": round(rapidness, 3) if math.isfinite(rapidness) else None,
        "half_width_ms": round(hw_ms, 3),
    }


def run_current_protocol(spike_mode: str, i_soma_seq: np.ndarray, dt_ms: float = 0.05) -> Dict[str, Any]:
    mna_sub = max(1, int(round(dt_ms / 0.05)))
    adex_sub = max(1, int(round(dt_ms / 0.125)))
    n = make_neuron(spike_mode, dt_ms=dt_ms, minimal_na_substeps=mna_sub, adex_substeps=adex_sub)
    T = len(i_soma_seq)
    v_d0 = np.zeros(T, dtype=np.float64)
    v_s = np.zeros(T, dtype=np.float64)
    v_a = np.zeros(T, dtype=np.float64)
    spk_times: List[float] = []
    i_ext = torch.zeros((1, n.n_comp), dtype=torch.float64)
    for t in range(T):
        i_ext[0, 4] = float(i_soma_seq[t])
        out = n.step(i_ext_pA=i_ext, dt_ms=dt_ms)
        v_d0[t] = float(out.v_mV[0, 0].item())
        v_s[t] = float(out.v_mV[0, 4].item())
        v_a[t] = float(out.v_mV[0, 5].item())
        if bool(out.spikes[0].item()):
            spk_times.append(round(float(out.spike_times_ms[0].item()), 4))
    return {"v_d0": v_d0, "v_s": v_s, "v_a": v_a, "spike_times_ms": spk_times}


def run_synaptic_protocol(
    spike_mode: str,
    g_ampa_dend: np.ndarray,
    g_nmda_dend: Optional[np.ndarray] = None,
    dt_ms: float = 0.5,
) -> Dict[str, Any]:
    n = make_neuron(spike_mode, dt_ms=dt_ms, minimal_na_substeps=10, adex_substeps=4)
    T = g_ampa_dend.shape[0]
    v_d = np.zeros((T, 4), dtype=np.float64)
    v_s = np.zeros(T, dtype=np.float64)
    v_a = np.zeros(T, dtype=np.float64)
    spk_times: List[float] = []
    ga = torch.zeros((1, n.n_comp), dtype=torch.float64)
    gn = torch.zeros((1, n.n_comp), dtype=torch.float64)
    for t in range(T):
        ga[0, :4] = torch.from_numpy(g_ampa_dend[t])
        if g_nmda_dend is not None:
            gn[0, :4] = torch.from_numpy(g_nmda_dend[t])
            out = n.step(g_ampa_nS=ga, g_nmda_nS=gn, dt_ms=dt_ms)
        else:
            out = n.step(g_ampa_nS=ga, dt_ms=dt_ms)
        v_d[t] = out.v_mV[0, :4].numpy()
        v_s[t] = float(out.v_mV[0, 4].item())
        v_a[t] = float(out.v_mV[0, 5].item())
        if bool(out.spikes[0].item()):
            spk_times.append(round(float(out.spike_times_ms[0].item()), 4))
    return {"v_d": v_d, "v_s": v_s, "v_a": v_a, "spike_times_ms": spk_times}


def biexp_kernel(t_ms: np.ndarray, tau_r: float, tau_d: float) -> np.ndarray:
    if tau_r <= 0.0:
        return np.exp(-t_ms / tau_d)
    t_pk = (tau_r * tau_d / (tau_d - tau_r)) * math.log(tau_d / tau_r)
    norm = 1.0 / (math.exp(-t_pk / tau_d) - math.exp(-t_pk / tau_r))
    return norm * (np.exp(-t_ms / tau_d) - np.exp(-t_ms / tau_r))


def validate_model(spike_mode: str) -> Dict[str, Any]:
    dt = 0.05
    res: Dict[str, Any] = {"spike_mode": spike_mode}

    amps = [0, 50, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 500]
    fi_curve = []
    rheobase = None
    ref_wave_ais = None
    ref_wave_soma = None
    for amp in amps:
        T = int(round(220.0 / dt))
        iseq = np.zeros(T, dtype=np.float64)
        iseq[int(round(10.0 / dt)):int(round(210.0 / dt))] = float(amp)
        tr = run_current_protocol(spike_mode, iseq, dt_ms=dt)
        spks = tr["spike_times_ms"]
        n_spks = len(spks)
        rate_hz = round(n_spks / 0.2, 2)
        lat_ms = round(spks[0] - 10.0, 3) if n_spks > 0 else None
        isis = [round(spks[i + 1] - spks[i], 3) for i in range(len(spks) - 1)]
        adapt_ratio = round(isis[-1] / isis[0], 3) if len(isis) >= 2 and isis[0] > 0 else None
        if n_spks > 0 and rheobase is None:
            rheobase = amp
        if amp == 300:
            ref_wave_ais = analyze_waveform(tr["v_a"], dt, dvdt_thresh=10.0)
            ref_wave_soma = analyze_waveform(tr["v_s"], dt, dvdt_thresh=5.0)
        fi_curve.append({
            "amp_pA": amp,
            "n_spikes": n_spks,
            "rate_Hz": rate_hz,
            "first_latency_ms": lat_ms,
            "first_isi_ms": isis[0] if isis else None,
            "last_isi_ms": isis[-1] if isis else None,
            "isi_adapt_ratio": adapt_ratio,
        })
    res["rheobase_pA"] = rheobase
    res["fi_curve_200ms"] = fi_curve
    res["waveform_300pA_ais"] = ref_wave_ais
    res["waveform_300pA_soma"] = ref_wave_soma

    ramps = []
    for slope in [5.0, 15.0, 25.0]:
        dur = min(150.0, 600.0 / slope + 15.0)
        T = int(round(dur / dt))
        t_arr = np.arange(T) * dt
        iseq = np.where(t_arr >= 5.0, slope * (t_arr - 5.0), 0.0)
        tr = run_current_protocol(spike_mode, iseq, dt_ms=dt)
        wf = analyze_waveform(tr["v_a"], dt, dvdt_thresh=10.0)
        ramps.append({
            "slope_pA_ms": slope,
            "n_spikes": len(tr["spike_times_ms"]),
            "first_spike_ms": tr["spike_times_ms"][0] if tr["spike_times_ms"] else None,
            "v_thresh_ais_mV": wf.get("v_thresh_mV"),
            "max_dvdt_ais_mV_ms": wf.get("max_dvdt_mV_ms"),
        })
    res["ramp_dynamic_threshold"] = ramps

    pre_hist = []
    for pre_i in [-60.0, 0.0, 80.0]:
        T = int(round(90.0 / dt))
        t_arr = np.arange(T) * dt
        iseq = np.where(t_arr < 40.0, pre_i, pre_i + 15.0 * (t_arr - 40.0))
        tr = run_current_protocol(spike_mode, iseq, dt_ms=dt)
        i40 = int(round(40.0 / dt))
        wf = analyze_waveform(tr["v_a"][i40:], dt, dvdt_thresh=10.0)
        pre_hist.append({
            "pre_hold_pA": pre_i,
            "v_ais_at_40ms_mV": round(float(tr["v_a"][i40]), 3),
            "v_thresh_ais_mV": wf.get("v_thresh_mV"),
            "max_dvdt_ais_mV_ms": wf.get("max_dvdt_mV_ms"),
            "n_spikes_post40": sum(1 for ts in tr["spike_times_ms"] if ts >= 40.0),
        })
    res["pre_history_threshold"] = pre_hist

    recovery = []
    for isi in [2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
        T = int(round((20.0 + isi + 20.0) / dt))
        t_arr = np.arange(T) * dt
        iseq = np.where(((t_arr >= 5.0) & (t_arr < 8.0)) | ((t_arr >= 5.0 + isi) & (t_arr < 8.0 + isi)), 450.0, 0.0)
        tr = run_current_protocol(spike_mode, iseq, dt_ms=dt)
        spks = tr["spike_times_ms"]
        s2 = [ts for ts in spks if ts >= 5.0 + isi - 0.1]
        i2_start = int(round((5.0 + isi) / dt))
        wf2 = analyze_waveform(tr["v_a"][i2_start:], dt, dvdt_thresh=10.0)
        recovery.append({
            "isi_ms": isi,
            "first_fired": any(ts < 5.0 + isi - 0.1 for ts in spks),
            "second_fired": len(s2) > 0,
            "second_v_thresh_mV": wf2.get("v_thresh_mV"),
            "second_peak_mV": wf2.get("peak_mV"),
            "second_max_dvdt_mV_ms": wf2.get("max_dvdt_mV_ms"),
        })
    res["paired_pulse_recovery"] = recovery

    rep_pulses = {}
    for freq in [20.0, 50.0]:
        period = 1000.0 / freq
        T = int(round((10.0 + 5 * period + 20.0) / dt))
        t_arr = np.arange(T) * dt
        iseq = np.zeros(T, dtype=np.float64)
        for k in range(5):
            t0 = 10.0 + k * period
            iseq[(t_arr >= t0) & (t_arr < t0 + 4.0)] = 400.0
        tr = run_current_protocol(spike_mode, iseq, dt_ms=dt)
        fired_per_pulse = []
        for k in range(5):
            t0 = 10.0 + k * period
            fired_per_pulse.append(any(t0 <= ts < t0 + period for ts in tr["spike_times_ms"]))
        rep_pulses[f"{int(freq)}Hz"] = {
            "n_fired": sum(fired_per_pulse),
            "reliability": round(sum(fired_per_pulse) / 5.0, 3),
            "per_pulse": fired_per_pulse,
            "spike_times_ms": tr["spike_times_ms"],
        }
    res["repeated_pulses"] = rep_pulses

    dur_dep = []
    for dur in [2.0, 5.0, 10.0, 20.0, 40.0]:
        T = int(round((dur + 30.0) / dt))
        t_arr = np.arange(T) * dt
        iseq = np.where((t_arr >= 5.0) & (t_arr < 5.0 + dur), 300.0, 0.0)
        tr = run_current_protocol(spike_mode, iseq, dt_ms=dt)
        dur_dep.append({
            "duration_ms": dur,
            "n_spikes": len(tr["spike_times_ms"]),
            "first_latency_ms": round(tr["spike_times_ms"][0] - 5.0, 3) if tr["spike_times_ms"] else None,
            "ais_peak_mV": round(float(np.max(tr["v_a"])), 3),
        })
    res["duration_dependence_300pA"] = dur_dep

    dt_syn = 0.5
    T_syn = 200
    t_syn = np.arange(T_syn) * dt_syn
    ga = np.zeros((T_syn, 4), dtype=np.float64)
    mask = t_syn >= 10.0
    ga[mask, 0] = 5.0 * biexp_kernel(t_syn[mask] - 10.0, 0.0, 6.0)
    tr_prop = run_synaptic_protocol(spike_mode, ga, dt_ms=dt_syn)
    v_rest = -71.0
    dp_d = float(np.max(tr_prop["v_d"][:, 0]) - v_rest)
    dp_s = float(np.max(tr_prop["v_s"]) - v_rest)
    dp_a = float(np.max(tr_prop["v_a"]) - v_rest)
    t_pk_d = float(np.argmax(tr_prop["v_d"][:, 0]) * dt_syn)
    t_pk_s = float(np.argmax(tr_prop["v_s"]) * dt_syn)
    t_pk_a = float(np.argmax(tr_prop["v_a"]) * dt_syn)
    res["dend_soma_ais_propagation_5nS"] = {
        "dend0_epsp_mV": round(dp_d, 3),
        "soma_epsp_mV": round(dp_s, 3),
        "ais_epsp_mV": round(dp_a, 3),
        "soma_to_dend_ratio": round(dp_s / dp_d, 4) if dp_d > 1e-6 else None,
        "ais_to_soma_ratio": round(dp_a / dp_s, 4) if dp_s > 1e-6 else None,
        "delay_dend_to_soma_ms": round(t_pk_s - t_pk_d, 3),
        "delay_soma_to_ais_ms": round(t_pk_a - t_pk_s, 3),
    }

    syn_amp = []
    for g_tot in [5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]:
        ga = np.zeros((T_syn, 4), dtype=np.float64)
        gn = np.zeros((T_syn, 4), dtype=np.float64)
        ga[mask, :] = (g_tot / 4.0) * biexp_kernel(t_syn[mask] - 10.0, 0.0, 6.0)[:, None]
        gn[mask, :] = (g_tot * 0.08 / 4.0) * biexp_kernel(t_syn[mask] - 10.0, 2.0, 60.0)[:, None]
        tr_a = run_synaptic_protocol(spike_mode, ga, None, dt_ms=dt_syn)
        tr_an = run_synaptic_protocol(spike_mode, ga, gn, dt_ms=dt_syn)
        syn_amp.append({
            "g_ampa_total_nS": g_tot,
            "ampa_only_spikes": len(tr_a["spike_times_ms"]),
            "ampa_only_lat_ms": round(tr_a["spike_times_ms"][0] - 10.0, 3) if tr_a["spike_times_ms"] else None,
            "ampa_nmda_spikes": len(tr_an["spike_times_ms"]),
            "ampa_nmda_lat_ms": round(tr_an["spike_times_ms"][0] - 10.0, 3) if tr_an["spike_times_ms"] else None,
        })
    res["synaptic_amplitude_sweep"] = syn_amp

    sync_dep = []
    for stag in [0.0, 5.0, 10.0, 20.0, 40.0]:
        ga = np.zeros((T_syn, 4), dtype=np.float64)
        gn = np.zeros((T_syn, 4), dtype=np.float64)
        for k in range(4):
            tk = 10.0 + k * (stag / 3.0)
            mk = t_syn >= tk
            ga[mk, k] += 8.0 * biexp_kernel(t_syn[mk] - tk, 0.0, 6.0)
            gn[mk, k] += 2.0 * biexp_kernel(t_syn[mk] - tk, 2.0, 60.0)
        tr_a = run_synaptic_protocol(spike_mode, ga, None, dt_ms=dt_syn)
        tr_an = run_synaptic_protocol(spike_mode, ga, gn, dt_ms=dt_syn)
        sync_dep.append({
            "stagger_span_ms": stag,
            "ampa_only_spikes": len(tr_a["spike_times_ms"]),
            "ampa_only_ais_peak_mV": round(float(np.max(tr_a["v_a"])), 3),
            "ampa_nmda_spikes": len(tr_an["spike_times_ms"]),
            "ampa_nmda_ais_peak_mV": round(float(np.max(tr_an["v_a"])), 3),
        })
    res["synchrony_dependence"] = sync_dep

    pat_res = {}
    for pat, (tA, tB) in [("A_then_B", (10.0, 25.0)), ("B_then_A", (25.0, 10.0))]:
        ga = np.zeros((T_syn, 4), dtype=np.float64)
        gn = np.zeros((T_syn, 4), dtype=np.float64)
        for k, (tk, gw) in enumerate([(tA, 10.0), (tA, 10.0), (tB, 5.0), (tB, 5.0)]):
            mk = t_syn >= tk
            ga[mk, k] += gw * biexp_kernel(t_syn[mk] - tk, 0.0, 6.0)
            gn[mk, k] += (0.25 * gw) * biexp_kernel(t_syn[mk] - tk, 2.0, 60.0)
        tr_a = run_synaptic_protocol(spike_mode, ga, None, dt_ms=dt_syn)
        tr_an = run_synaptic_protocol(spike_mode, ga, gn, dt_ms=dt_syn)
        pat_res[pat] = {
            "ampa_only_spikes": len(tr_a["spike_times_ms"]),
            "ampa_only_first_spk_ms": tr_a["spike_times_ms"][0] if tr_a["spike_times_ms"] else None,
            "ampa_nmda_spikes": len(tr_an["spike_times_ms"]),
            "ampa_nmda_first_spk_ms": tr_an["spike_times_ms"][0] if tr_an["spike_times_ms"] else None,
            "ampa_nmda_ais_peak_mV": round(float(np.max(tr_an["v_a"])), 3),
        }
    res["temporal_pattern_asymmetry"] = pat_res
    return res


def investigate_octave_replay_open_item() -> Dict[str, Any]:
    if not OCTAVE_EXE.exists() or not (OCTAVE_DIR / "sample_traces_5c5.csv").exists():
        return {"status": "skipped_files_missing"}

    m_code = (
        'source("xc_common.m");\n'
        'P = phase5_out();\n'
        'raw = fileread("sample_traces_5c5.csv");\n'
        'lines = strsplit(strtrim(raw), "\\n");\n'
        'T = []; K = {};\n'
        'for i = 2:numel(lines)\n'
        '  p = strsplit(lines{i}, ",");\n'
        '  K{end+1} = [p{1} "|" p{2}];\n'
        '  T(end+1,:) = str2double(p(3:9));\n'
        'endfor\n'
        'sel = find(strcmp(K, "P3_TemporalSequence_OrderTransfer__linear_fix|label_0"));\n'
        't = T(sel,2); vs = T(sel,3); va = T(sel,4); w = T(sel,5); iax = T(sel,6);\n'
        'opt = odeset("RelTol", 1e-9, "AbsTol", 1e-11, "MaxStep", 0.05);\n'
        'Iax_fn = @(tt) interp1(t, iax, tt, "linear");\n'
        '[tt1, yy1] = ode45(@(a, y) f_iso_drive(a, y, P, Iax_fn(a)), [0 79], [P.EL; 0], opt);\n'
        'k1 = find(yy1(:,1) >= P.Vpeak, 1);\n'
        't_sp1 = NaN; if (!isempty(k1)) t_sp1 = tt1(k1); endif\n'
        'Vs_fn = @(tt) interp1(t, vs, tt, "linear");\n'
        'f_vc = @(a, y) f_iso_drive(a, y, P, P.gsa * (Vs_fn(a) - y(1)));\n'
        '[tt2, yy2] = ode45(f_vc, [0 79], [P.EL; 0], opt);\n'
        'Vr2 = interp1(tt2, yy2(:,1), t);\n'
        'k2 = find(yy2(:,1) >= P.Vpeak, 1);\n'
        't_sp2 = NaN; if (!isempty(k2)) t_sp2 = tt2(k2); endif\n'
        'printf("RECORDED_MAX=%.4f\\n", max(va));\n'
        'printf("ISO_CURRENT_SOURCE_SPIKE_MS=%.4f\\n", t_sp1);\n'
        'printf("VOLTAGE_COUPLED_MAX=%.4f\\n", max(yy2(:,1)));\n'
        'printf("VOLTAGE_COUPLED_SPIKE_MS=%.4f\\n", t_sp2);\n'
        'printf("VOLTAGE_COUPLED_RMS_DIFF=%.4f\\n", sqrt(mean((Vr2 - va).^2)));\n'
        'printf("VOLTAGE_COUPLED_MAX_ABS_DIFF=%.4f\\n", max(abs(Vr2 - va)));\n'
    )
    tmp_m = OCTAVE_DIR / "_tmp_phase5c8_vc_check.m"
    try:
        tmp_m.write_text(m_code, encoding="utf-8", newline="\n")
        cp = subprocess.run(
            [str(OCTAVE_EXE), "--no-gui", "--quiet", str(tmp_m.name)],
            cwd=str(OCTAVE_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        parsed = {}
        for line in cp.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                parsed[k.strip()] = v.strip()
        return {
            "status": "ok" if cp.returncode == 0 else "error",
            "returncode": cp.returncode,
            "parsed": parsed,
            "stderr": cp.stderr.strip()[:400],
        }
    finally:
        if tmp_m.exists():
            tmp_m.unlink()


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    print("Running Phase 5C.8 WP4 AIS validation (minimal_na vs adex)...", flush=True)
    mna = validate_model("minimal_na")
    adex = validate_model("adex")
    oct_check = investigate_octave_replay_open_item()

    payload = {
        "phase": "5C.8",
        "work_package": "WP4_minimal_na_ais_validation",
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
        "human_literature_benchmarks": {
            "tian_2014_pmc4172021": "Human cortical pyramidal AIS expresses NaV1.2 (proximal peak) and NaV1.6 (distal peak), NaV1.1 absent; PV+ cartridges target distal NaV1.6 region.",
            "testa_silva_2014_pmc4244038": "Human L2/3 temporal cortex pyramidal neurons (n=23) maintain mean AP onset rapidity >32 ms^-1 across 1-30 Hz and track inputs up to 1000 cycles/s.",
            "dandi_002018_sample_sub592433014_L5IT_caveat": {
                "note": "Single sample trace (nearest metadata match L5 IT, NOT an L2/3 cohort statistic)",
                "soma_thresh_mV": -41.406,
                "soma_peak_mV": 30.656,
                "soma_max_dvdt_mV_ms": 292.97,
                "soma_onset_rapidness_per_ms": 43.75,
                "soma_half_width_ms": 0.76,
            },
        },
        "models": {"minimal_na": mna, "adex": adex},
        "octave_open_item_p3_linear_fix_label0": oct_check,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {OUT_PATH} in {payload['elapsed_s']}s", flush=True)
    print("minimal_na rheobase:", mna["rheobase_pA"], "300pA AIS wf:", mna["waveform_300pA_ais"])
    print("adex       rheobase:", adex["rheobase_pA"], "300pA AIS wf:", adex["waveform_300pA_ais"])
    print("Octave P3 linear_fix label_0 check:", oct_check.get("parsed"))


if __name__ == "__main__":
    main()
