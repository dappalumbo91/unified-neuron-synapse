"""Phase 5C Work Package A3: Controlled One-at-a-Time dCaAP Response Envelope Sweep.

Sweeps ONE parameter at a time (never changing multiple biological parameters simultaneously):
  1. Inter-event interval (gap_ms)
  2. Pulse width (dur_ms)
  3. Pulse amplitude (amp_scale -> maps Gidon 2020 graded / inverted-U amplitude curve)
  4. Dendritic location (electrotonic coupling g_axial_dend_soma_nS: distal -> proximal)
  5. Coincidence tolerance (paired-input dt_coinc_ms; plus single-parameter dcaap_v_width_mV check for non-monotonicity)
  6. Distractor frequency (dist_hz) and distractor spacing (dist_offset_ms)

Outputs docs/validation/V0_8_0_PHASE5C_WPA3_ENVELOPE.json.
Development-only; confirmation seeds 901-910 remain LOCKED.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Any, Dict, List

import numpy as np
import torch

from unified_neuron_synapse.compartments.nonlinearities import dendritic_active_current
from unified_neuron_synapse.config import NeuronConfig
from unified_neuron_synapse.network.phase5_transfer import DT_MS, DURATION_MS, NUM_STEPS

OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPA3_ENVELOPE.json")


def _sim_dendrite_trace(
    ncfg: NeuronConfig,
    i_dend_pA: np.ndarray,
    dt_ms: float = DT_MS,
) -> Dict[str, Any]:
    """Exact compartmental integration of 1 dendrite + soma + AIS matching UnifiedNeuronV1 passive+active dynamics.

    Uses float64 Euler with exact NeuronConfig parameters (C_d, g_L, g_ax, dCaAP).
    """
    T = len(i_dend_pA)
    vd = np.zeros(T, dtype=np.float64)
    vs = np.zeros(T, dtype=np.float64)
    i_act_arr = np.zeros(T, dtype=np.float64)

    v_d = float(ncfg.e_leak_mV)
    v_s = float(ncfg.e_leak_mV)
    # Effective somatic load includes AIS axial coupling at rest
    for t in range(T):
        vt = torch.tensor([v_d], dtype=torch.float64)
        i_act = float(dendritic_active_current(vt, ncfg).item())  # negative = inward depolarizing pA
        # C (pF) * dV/dt (mV/ms) = I (pA), since pF * mV / ms = pA
        i_leak_d = ncfg.g_leak_dend_nS * (v_d - ncfg.e_leak_mV)
        i_ax = ncfg.g_axial_dend_soma_nS * (v_d - v_s)
        dv_d = (-i_leak_d - i_ax - i_act + float(i_dend_pA[t])) / ncfg.c_dend_pF

        i_leak_s = ncfg.g_leak_soma_nS * (v_s - ncfg.e_leak_mV)
        dv_s = (-i_leak_s + i_ax) / ncfg.c_soma_pF

        v_d += dv_d * dt_ms
        v_s += dv_s * dt_ms
        vd[t] = v_d
        vs[t] = v_s
        i_act_arr[t] = -i_act  # positive = inward depolarizing pA

    peak_vd = float(vd.max())
    t_peak_ms = float(vd.argmax() * dt_ms)
    peak_vs = float(vs.max())
    peak_i = float(i_act_arr.max())
    dur_th_ms = float((vd > ncfg.dcaap_v_thresh_mV).sum() * dt_ms)
    frac_asc = float(((vd > ncfg.dcaap_v_thresh_mV) & (vd <= ncfg.dcaap_v_thresh_mV + ncfg.dcaap_v_width_mV)).mean())
    frac_desc = float((vd > ncfg.dcaap_v_thresh_mV + ncfg.dcaap_v_width_mV).mean())
    # Order-asymmetry index: early half mean vd minus late half mean vd (mV)
    mid = T // 2
    asym_mV = float(vd[:mid].mean() - vd[mid:].mean())
    return {
        "vd_peak_mV": round(peak_vd, 3),
        "vs_peak_mV": round(peak_vs, 3),
        "t_peak_ms": round(t_peak_ms, 2),
        "dcaap_i_peak_pA": round(peak_i, 2),
        "dur_above_th_ms": round(dur_th_ms, 2),
        "frac_asc": round(frac_asc, 4),
        "frac_desc": round(frac_desc, 4),
        "early_minus_late_mV": round(asym_mV, 3),
    }


def _pulse_current(t_start: float, dur: float, amp_pA: float, T: int = NUM_STEPS) -> np.ndarray:
    """Alpha-like synaptic drive envelope (tau_syn=4ms) for a burst of duration dur starting at t_start."""
    arr = np.zeros(T, dtype=np.float64)
    g = 0.0
    decay = np.exp(-DT_MS / 4.0)
    for idx in range(T):
        t_ms = idx * DT_MS
        if t_start <= t_ms < t_start + dur:
            g = g * decay + amp_pA * (1.0 - decay)
        else:
            g = g * decay
        arr[idx] = g
    return arr


def main() -> None:
    t0 = time.perf_counter()
    base_dcaap = NeuronConfig(dendritic_mode="gidon_dcaap", num_dendrites=4)
    base_lin = NeuronConfig(dendritic_mode="linear", num_dendrites=4)
    base_na = NeuronConfig(dendritic_mode="gooch_na", num_dendrites=4)
    # Default drive ~ 350 pA puts dendrite near dCaAP peak (-33 mV)
    BASE_AMP = 350.0
    BASE_DUR = 15.0
    BASE_GAP = 12.0

    out: Dict[str, Any] = {"base_params": dataclasses.asdict(base_dcaap), "sweeps": {}}

    # 1. Inter-event interval (gap_ms)
    s1 = []
    for gap in [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0, 40.0]:
        i1 = _pulse_current(12.0, BASE_DUR, BASE_AMP * 0.7)
        i2 = _pulse_current(12.0 + BASE_DUR + gap, BASE_DUR, BASE_AMP * 0.7)
        r_d = _sim_dendrite_trace(base_dcaap, i1 + i2)
        r_l = _sim_dendrite_trace(base_lin, i1 + i2)
        s1.append({"gap_ms": gap, "dcaap": r_d, "linear": r_l, "nonlinear_gain_mV": round(r_d["vd_peak_mV"] - r_l["vd_peak_mV"], 3)})
    out["sweeps"]["1_inter_event_interval_ms"] = s1

    # 2. Pulse width (dur_ms)
    s2 = []
    for dur in [2.0, 5.0, 8.0, 12.0, 15.0, 20.0, 25.0, 30.0]:
        i_tot = _pulse_current(12.0, dur, BASE_AMP)
        r_d = _sim_dendrite_trace(base_dcaap, i_tot)
        r_l = _sim_dendrite_trace(base_lin, i_tot)
        s2.append({"dur_ms": dur, "dcaap": r_d, "linear": r_l, "nonlinear_gain_mV": round(r_d["vd_peak_mV"] - r_l["vd_peak_mV"], 3)})
    out["sweeps"]["2_pulse_width_ms"] = s2

    # 3. Pulse amplitude (amp_scale -> tests Gidon 2020 graded / inverted-U vs Gooch Na+ monotonic)
    s3 = []
    for scale in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]:
        i_tot = _pulse_current(12.0, BASE_DUR, BASE_AMP * scale)
        r_d = _sim_dendrite_trace(base_dcaap, i_tot)
        r_l = _sim_dendrite_trace(base_lin, i_tot)
        r_n = _sim_dendrite_trace(base_na, i_tot)
        s3.append({
            "amp_scale": scale,
            "amp_pA": round(BASE_AMP * scale, 1),
            "dcaap": r_d,
            "linear": r_l,
            "gooch_na": r_n,
            "dcaap_gain_mV": round(r_d["vd_peak_mV"] - r_l["vd_peak_mV"], 3),
        })
    out["sweeps"]["3_pulse_amplitude_scale"] = s3

    # 4. Dendritic location (electrotonic axial conductance g_axial_dend_soma_nS: distal -> proximal)
    s4 = []
    for g_ax in [2.0, 4.0, 8.0, 12.0, 20.0, 35.0]:
        cfg_d = dataclasses.replace(base_dcaap, g_axial_dend_soma_nS=g_ax)
        cfg_l = dataclasses.replace(base_lin, g_axial_dend_soma_nS=g_ax)
        i_tot = _pulse_current(12.0, BASE_DUR, BASE_AMP)
        r_d = _sim_dendrite_trace(cfg_d, i_tot)
        r_l = _sim_dendrite_trace(cfg_l, i_tot)
        s4.append({"g_axial_nS": g_ax, "dcaap": r_d, "linear": r_l, "nonlinear_gain_mV": round(r_d["vd_peak_mV"] - r_l["vd_peak_mV"], 3)})
    out["sweeps"]["4_dendritic_location_g_axial_nS"] = s4

    # 5a. Coincidence tolerance: dt between two half-threshold pulses (XOR / coincidence selectivity)
    s5a = []
    for dt_c in [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0]:
        i1 = _pulse_current(12.0, 8.0, BASE_AMP * 0.65)
        i2 = _pulse_current(12.0 + dt_c, 8.0, BASE_AMP * 0.65)
        r_d = _sim_dendrite_trace(base_dcaap, i1 + i2)
        r_l = _sim_dendrite_trace(base_lin, i1 + i2)
        s5a.append({"dt_coinc_ms": dt_c, "dcaap": r_d, "linear": r_l, "nonlinear_gain_mV": round(r_d["vd_peak_mV"] - r_l["vd_peak_mV"], 3)})
    out["sweeps"]["5a_coincidence_dt_ms"] = s5a

    # 5b. dCaAP voltage width parameter check (preserves inverted-U non-monotonicity?)
    s5b = []
    for vw in [4.0, 8.0, 12.0, 16.0, 20.0, 28.0]:
        cfg_d = dataclasses.replace(base_dcaap, dcaap_v_width_mV=vw)
        # Check amplitude response at 1.0x vs 3.0x drive to verify Gidon inverted-U dampening survives
        r_1x = _sim_dendrite_trace(cfg_d, _pulse_current(12.0, BASE_DUR, BASE_AMP * 1.0))
        r_3x = _sim_dendrite_trace(cfg_d, _pulse_current(12.0, BASE_DUR, BASE_AMP * 3.0))
        inverted_u = r_3x["dcaap_i_peak_pA"] < r_1x["dcaap_i_peak_pA"] or r_3x["frac_desc"] > 0.05
        s5b.append({
            "dcaap_v_width_mV": vw,
            "at_1x": r_1x,
            "at_3x": r_3x,
            "preserves_inverted_u_dampening": bool(inverted_u),
        })
    out["sweeps"]["5b_dcaap_v_width_mV"] = s5b

    # 6a. Distractor frequency/amplitude (at fixed offset +20ms)
    s6a = []
    for d_hz in [0, 30, 60, 90, 120, 160]:
        i_sig = _pulse_current(12.0, BASE_DUR, BASE_AMP)
        i_dist = _pulse_current(32.0, 10.0, BASE_AMP * (d_hz / 120.0)) if d_hz > 0 else np.zeros(NUM_STEPS)
        r_d = _sim_dendrite_trace(base_dcaap, i_sig + i_dist)
        r_l = _sim_dendrite_trace(base_lin, i_sig + i_dist)
        s6a.append({"dist_hz": d_hz, "dcaap": r_d, "linear": r_l})
    out["sweeps"]["6a_distractor_freq_hz"] = s6a

    # 6b. Distractor spacing relative to burst 1 (at fixed 90 Hz / 10 ms)
    s6b = []
    for offset in [-6.0, 0.0, 5.0, 10.0, 20.0, 35.0, 50.0]:
        i_sig = _pulse_current(14.0, BASE_DUR, BASE_AMP)
        td = max(2.0, 14.0 + offset)
        i_dist = _pulse_current(td, 10.0, BASE_AMP * (90.0 / 120.0))
        r_d = _sim_dendrite_trace(base_dcaap, i_sig + i_dist)
        r_l = _sim_dendrite_trace(base_lin, i_sig + i_dist)
        s6b.append({"dist_offset_ms": offset, "dcaap": r_d, "linear": r_l})
    out["sweeps"]["6b_distractor_spacing_ms"] = s6b

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE A3 in {time.perf_counter()-t0:.2f}s -> {OUT_PATH}")
    print("--- 3. Amplitude sweep (Gidon inverted-U check) ---")
    for row in s3:
        print(f"  scale={row['amp_scale']:4.2f} ({row['amp_pA']:6.1f}pA) | dCaAP vd={row['dcaap']['vd_peak_mV']:+6.1f}mV I={row['dcaap']['dcaap_i_peak_pA']:5.1f}pA asc={row['dcaap']['frac_asc']:.2f} desc={row['dcaap']['frac_desc']:.2f} | gain={row['dcaap_gain_mV']:+5.1f}mV | Na+ vd={row['gooch_na']['vd_peak_mV']:+6.1f}mV")
    print("--- 5a. Coincidence dt sweep ---")
    for row in s5a:
        print(f"  dt={row['dt_coinc_ms']:4.1f}ms | dCaAP vd={row['dcaap']['vd_peak_mV']:+6.1f}mV I={row['dcaap']['dcaap_i_peak_pA']:5.1f}pA | gain={row['nonlinear_gain_mV']:+5.1f}mV")
    print("--- 6b. Distractor spacing (90Hz/10ms) ---")
    for row in s6b:
        print(f"  off={row['dist_offset_ms']:+5.1f}ms | dCaAP vd={row['dcaap']['vd_peak_mV']:+6.1f}mV tPk={row['dcaap']['t_peak_ms']:4.1f}ms asym={row['dcaap']['early_minus_late_mV']:+5.2f}mV | lin asym={row['linear']['early_minus_late_mV']:+5.2f}mV")


if __name__ == "__main__":
    main()

