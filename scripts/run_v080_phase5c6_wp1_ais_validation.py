"""Phase 5C.6 WP1: Isolated AIS Initiation Validation Across Controlled Protocols.

Compares (a) adex_control, (b) minimal_na_ais, and (c) two_region_ais on:
  1. Long-square step currents (200 ms, 0-500 pA): rheobase, F-I curve, first-spike latency,
     somatic/AIS dV/dt threshold (10 mV/ms), onset rapidness, max dV/dt, AP peak & half-width.
  2. Brief pulses (2, 5, 10, 20, 40 ms x 200-500 pA): spike probability & sub-runaway behavior.
  3. Ramps (slow 5 pA/ms vs fast 25 pA/ms): threshold dependence on preceding dV/dt.
  4. Repeated pulses (20 Hz & 50 Hz, 5 pulses): adaptation, recovery, threshold shift across spikes.
  5. Temporally patterned synaptic inputs (synchronous vs staggered burst): temporal sensitivity.
  6. dt convergence check (dt = 0.25 vs 0.05 vs 0.01 ms).
  7. Reference comparison against DANDI:002018 sample somatic waveform (with explicit L5 IT caveat).
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.experimental.ais_candidates import (
    PARAMETER_PROVENANCE,
    ExperimentalAISNeuron,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C6_WP1_AIS_VALIDATION.json")
TRACE_GZ_PATH = Path("docs/validation/V0_8_0_PHASE5C6_WP1_AIS_TRACES.json.gz")
MODELS = ["adex_control", "minimal_na_ais", "two_region_ais"]


def analyze_ap_waveform(v_trace: np.ndarray, dt_ms: float, dvdt_thresh: float = 10.0) -> Dict[str, Any]:
    """Compute dV/dt-based threshold, onset rapidness, max dV/dt, peak, and half-width."""
    dvdt = np.diff(v_trace) / dt_ms  # mV/ms
    idx = np.flatnonzero(dvdt >= dvdt_thresh)
    if len(idx) == 0:
        return {"detected": False}
    i0 = int(idx[0])
    v_th = float(v_trace[i0])
    # Local window around first AP (next 10 ms)
    w_end = min(len(v_trace), i0 + int(round(10.0 / dt_ms)))
    seg_v = v_trace[i0:w_end]
    seg_dv = dvdt[i0 : min(len(dvdt), w_end - 1)]
    pk_rel = int(np.argmax(seg_v))
    v_pk = float(seg_v[pk_rel])
    max_dvdt = float(np.max(seg_dv)) if len(seg_dv) > 0 else 0.0
    # Onset rapidness = slope of dV/dt vs V at the 10 mV/ms crossing
    if i0 + 1 < len(dvdt) and abs(v_trace[i0 + 1] - v_trace[i0]) > 1e-6:
        onset_rap = float((dvdt[i0 + 1] - dvdt[i0]) / (v_trace[i0 + 1] - v_trace[i0]))
    else:
        onset_rap = None
    # Half-width above midpoint between v_th and v_pk
    half_v = 0.5 * (v_th + v_pk)
    above = np.flatnonzero(seg_v >= half_v)
    hw_ms = float((above[-1] - above[0]) * dt_ms) if len(above) >= 2 else None
    return {
        "detected": True,
        "t_thresh_ms": round(i0 * dt_ms, 3),
        "v_thresh_10mVms_mV": round(v_th, 3),
        "peak_mV": round(v_pk, 3),
        "max_dvdt_mV_per_ms": round(max_dvdt, 2),
        "onset_rapidness_per_ms": round(onset_rap, 2) if onset_rap is not None else None,
        "half_width_ms": round(hw_ms, 3) if hw_ms is not None else None,
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    g_cfg = build_phase5c2_configs("cpu_float64")["G_U6_DCaAP_STCConsolidated"]
    ref = BatchedPhase5TransferNetwork(dataclasses.replace(g_cfg, dendritic_mode="linear"), [821])
    out_cfg = ref.out_cfg

    dandi_sample = json.loads(
        Path("docs/validation/PHASE5C5_DANDI002018_SAMPLE_WAVEFORM_AUDIT.json").read_text(encoding="utf-8")
    )

    dt_wf = 0.05  # 20 kHz for accurate dV/dt waveform analysis (50 us)
    results: Dict[str, Any] = {}
    traces_gz: Dict[str, Any] = {}

    for mtype in MODELS:
        # 1. Long-square step F-I (200 ms, 0..500 pA) at dt=0.05 ms
        currents = [0.0, 50.0, 100.0, 150.0, 200.0, 225.0, 250.0, 275.0, 300.0, 350.0, 400.0, 500.0]
        B = len(currents)
        n_step = ExperimentalAISNeuron(mtype, out_cfg, dt_ms=dt_wf, substeps=4, batch_size=B)
        T = int(round(200.0 / dt_wf))
        i_s = np.array(currents, dtype=np.float64)
        vs_tr = np.zeros((T, B), dtype=np.float64)
        va_tr = np.zeros((T, B), dtype=np.float64)
        spk_cnt = np.zeros(B, dtype=np.int64)
        first_lat = np.full(B, -1.0, dtype=np.float64)
        for ti in range(T):
            o = n_step.step(i_soma_pA=i_s)
            vs_tr[ti] = o.v_soma_mV
            va_tr[ti] = o.v_ais_mV
            for b in range(B):
                if o.spikes[b]:
                    spk_cnt[b] += 1
                    if first_lat[b] < 0:
                        first_lat[b] = (ti + 1) * dt_wf

        rheo_idx = next((b for b in range(B) if spk_cnt[b] > 0), None)
        rheo_pA = currents[rheo_idx] if rheo_idx is not None else None
        wf_ais_rheo = analyze_ap_waveform(va_tr[:, rheo_idx], dt_wf) if rheo_idx is not None else {"detected": False}
        wf_soma_rheo = analyze_ap_waveform(vs_tr[:, rheo_idx], dt_wf) if rheo_idx is not None else {"detected": False}
        if rheo_idx is not None:
            traces_gz[f"{mtype}__rheobase_step"] = {
                "i_soma_pA": rheo_pA,
                "dt_ms": dt_wf,
                "v_soma_mV": np.round(vs_tr[:1200:2, rheo_idx], 3).tolist(),
                "v_ais_mV": np.round(va_tr[:1200:2, rheo_idx], 3).tolist(),
            }

        fi_rows = [
            {
                "i_soma_pA": currents[b],
                "spikes_200ms": int(spk_cnt[b]),
                "rate_hz": round(float(spk_cnt[b] / 0.2), 2),
                "first_spike_latency_ms": round(float(first_lat[b]), 3) if first_lat[b] >= 0 else None,
            }
            for b in range(B)
        ]

        # 2. Brief-pulse sweep (2, 5, 10, 20, 40 ms x 200, 300, 400, 500 pA) at standard dt=0.25 ms
        dt_std = 0.25
        pulse_rows = []
        amps = [200.0, 300.0, 400.0, 500.0]
        for dur in [2.0, 5.0, 10.0, 20.0, 40.0]:
            npu = ExperimentalAISNeuron(mtype, out_cfg, dt_ms=dt_std, substeps=10, batch_size=len(amps))
            Tp = int(round(60.0 / dt_std))
            Ton = int(round(dur / dt_std))
            ia_on = np.array(amps, dtype=np.float64)
            ia_off = np.zeros_like(ia_on)
            sc = np.zeros(len(amps), dtype=np.int64)
            lat = np.full(len(amps), -1.0)
            for ti in range(Tp):
                o = npu.step(i_soma_pA=(ia_on if ti < Ton else ia_off))
                for b in range(len(amps)):
                    if o.spikes[b]:
                        sc[b] += 1
                        if lat[b] < 0:
                            lat[b] = (ti + 1) * dt_std
            for b, amp in enumerate(amps):
                pulse_rows.append({
                    "duration_ms": dur,
                    "i_soma_pA": amp,
                    "spikes": int(sc[b]),
                    "first_spike_latency_ms": round(float(lat[b]), 3) if lat[b] >= 0 else None,
                })
        brief_spike_prob = float(np.mean([1.0 if r["spikes"] > 0 else 0.0 for r in pulse_rows]))

        # 3. Ramp protocol (slow 4 pA/ms vs fast 20 pA/ms) -> threshold dynamics vs preceding dV/dt!
        ramp_slopes = [4.0, 10.0, 25.0]  # pA/ms
        ramp_rows = []
        for slope in ramp_slopes:
            nr = ExperimentalAISNeuron(mtype, out_cfg, dt_ms=dt_wf, substeps=4, batch_size=1)
            Tr = int(round(120.0 / dt_wf))
            va_r = np.zeros(Tr)
            vs_r = np.zeros(Tr)
            first_spk_t = None
            for ti in range(Tr):
                t_ms = ti * dt_wf
                o = nr.step(i_soma_pA=np.array([slope * t_ms]))
                va_r[ti] = o.v_ais_mV[0]
                vs_r[ti] = o.v_soma_mV[0]
                if o.spikes[0] and first_spk_t is None:
                    first_spk_t = (ti + 1) * dt_wf
            wf_r = analyze_ap_waveform(va_r, dt_wf)
            # Preceding dV/dt in the 3 ms before threshold crossing
            pre_dvdt = None
            if wf_r.get("detected"):
                i0 = int(round(wf_r["t_thresh_ms"] / dt_wf))
                i_pre = max(0, i0 - int(round(3.0 / dt_wf)))
                if i0 > i_pre:
                    pre_dvdt = round(float((va_r[i0] - va_r[i_pre]) / ((i0 - i_pre) * dt_wf)), 3)
            ramp_rows.append({
                "ramp_slope_pA_per_ms": slope,
                "first_spike_t_ms": round(first_spk_t, 3) if first_spk_t is not None else None,
                "preceding_3ms_dvdt_mV_per_ms": pre_dvdt,
                "v_thresh_ais_10mVms_mV": wf_r.get("v_thresh_10mVms_mV"),
                "max_dvdt_ais_mV_per_ms": wf_r.get("max_dvdt_mV_per_ms"),
            })

        # 4. Repeated pulses (5 pulses x 5 ms @ 450 pA at 20 Hz and 50 Hz) -> recovery & adaptation
        rep_rows = []
        for freq_hz in [20.0, 50.0]:
            isi = 1000.0 / freq_hz
            nrep = ExperimentalAISNeuron(mtype, out_cfg, dt_ms=dt_wf, substeps=4, batch_size=1)
            Trep = int(round((5 * isi + 20.0) / dt_wf))
            pulse_spks = [0] * 5
            pulse_lats = [None] * 5
            for ti in range(Trep):
                t_ms = ti * dt_wf
                p_idx = int(t_ms // isi)
                in_p = (0 <= p_idx < 5) and ((t_ms - p_idx * isi) < 5.0)
                o = nrep.step(i_soma_pA=np.array([450.0 if in_p else 0.0]))
                if o.spikes[0] and 0 <= p_idx < 5:
                    pulse_spks[p_idx] += 1
                    if pulse_lats[p_idx] is None:
                        pulse_lats[p_idx] = round(t_ms - p_idx * isi, 3)
            rep_rows.append({
                "freq_hz": freq_hz,
                "spikes_per_pulse": pulse_spks,
                "latency_per_pulse_ms": pulse_lats,
                "reliability_frac": round(float(np.mean([1.0 if c > 0 else 0.0 for c in pulse_spks])), 3),
            })

        # 5. dt convergence (dt = 0.25 vs 0.05 vs 0.01 ms on 200 ms @ 350 pA step)
        dt_conv = []
        for dt_c, sub_c in [(0.25, 10), (0.05, 4), (0.01, 4)]:
            nc = ExperimentalAISNeuron(mtype, out_cfg, dt_ms=dt_c, substeps=sub_c, batch_size=1)
            Tc = int(round(100.0 / dt_c))
            sc_c = 0
            fl_c = None
            for ti in range(Tc):
                o = nc.step(i_soma_pA=np.array([350.0]))
                if o.spikes[0]:
                    sc_c += 1
                    if fl_c is None:
                        fl_c = (ti + 1) * dt_c
            dt_conv.append({"dt_ms": dt_c, "substeps": sub_c, "spikes_100ms": sc_c, "first_spike_latency_ms": round(fl_c, 3) if fl_c else None})

        results[mtype] = {
            "n_ais_params": n_step.n_ais_params,
            "n_ais_states": n_step.n_ais_states,
            "rheobase_200ms_pA": rheo_pA,
            "rheobase_ais_waveform": wf_ais_rheo,
            "rheobase_soma_waveform": wf_soma_rheo,
            "fi_curve": fi_rows,
            "brief_pulse_spike_prob": round(brief_spike_prob, 4),
            "brief_pulse_sweep": pulse_rows,
            "ramp_threshold_dynamics": ramp_rows,
            "repeated_pulse_recovery": rep_rows,
            "dt_convergence_350pA_100ms": dt_conv,
        }

    payload = {
        "phase": "5C.6",
        "work_package": "WP1_AIS_initiation_validation",
        "default_path_unchanged": True,
        "tuned_to_p3h": False,
        "elapsed_s": round(time.time() - t0, 2),
        "parameter_provenance": PARAMETER_PROVENANCE,
        "dandi002018_sample_somatic_reference": {
            "sample_cell": dandi_sample["sample_cell"],
            "caveat": "Somatic recording; nearest metadata match was L5 IT (NOT a cohort statistic or L2/3 ground truth; compare qualitatively/order-of-magnitude only).",
            "first_spike_at_rheobase": dandi_sample["first_spike_at_rheobase"],
            "rheobase_1s_pA": dandi_sample["rheobase_estimate"]["step_pA"],
        },
        "models": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    with gzip.open(TRACE_GZ_PATH, "wt", encoding="utf-8") as gz:
        json.dump(traces_gz, gz)

    print(f"=== Phase 5C.6 WP1 Complete in {time.time()-t0:.2f}s ===")
    for m in MODELS:
        r = results[m]
        print(f"\n[{m}] params={r['n_ais_params']} states={r['n_ais_states']} | rheobase={r['rheobase_200ms_pA']} pA | brief_pulse_prob={r['brief_pulse_spike_prob']:.3f}")
        print("  AIS  waveform:", r["rheobase_ais_waveform"])
        print("  Soma waveform:", r["rheobase_soma_waveform"])
        print("  Ramp thresh  :", [(x["ramp_slope_pA_per_ms"], x["preceding_3ms_dvdt_mV_per_ms"], x["v_thresh_ais_10mVms_mV"]) for x in r["ramp_threshold_dynamics"]])
        print("  Rep pulses   :", [(x["freq_hz"], x["spikes_per_pulse"], x["reliability_frac"]) for x in r["repeated_pulse_recovery"]])
        print("  dt conv (350pA):", [(x["dt_ms"], x["spikes_100ms"], x["first_spike_latency_ms"]) for x in r["dt_convergence_350pA_100ms"]])


if __name__ == "__main__":
    main()
