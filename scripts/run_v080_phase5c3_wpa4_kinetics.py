"""Phase 5C.3 WP-A4: Single-compartment kinetic dCaAP temporal characterization & sweeps.

Primary human reference: Gidon et al. (2020), Science 367:83-87 (PMID 31896716) —
human L2/3 pyramidal apical dendritic Ca2+ action potentials (dCaAPs) with graded
non-monotonic anti-coincidence (XOR-like) activation.
Separate mechanism (NOT conflated): Gooch et al. (2022) — fast Na+ dendritic spikes.
Unsupported kinetic details (e.g., repolarization conductance, explicit refractory
variable) are explicitly labeled as engineering hypotheses.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1


def make_neuron(kw: Dict[str, Any]) -> UnifiedNeuronV1:
    cfg = NeuronConfig(
        num_dendrites=4,
        c_dend_pF=17.5,
        g_leak_dend_nS=1.0,
        g_axial_dend_soma_nS=6.0,
        e_leak_mV=-71.0,
        dendritic_mode="gidon_dcaap",
        **kw,
    )
    scfg = SolverConfig(dt_ms=0.2)
    return UnifiedNeuronV1(cfg, scfg, batch_size=1)


def run_dend_trace(
    kw: Dict[str, Any],
    pulses_d0: List[Tuple[float, float, float]],  # (t_start_ms, dur_ms, g_ampa_nS)
    pulses_d1: List[Tuple[float, float, float]] | None = None,
    t_total_ms: float = 100.0,
    dt_ms: float = 0.2,
) -> Dict[str, np.ndarray]:
    n = make_neuron(kw)
    n.reset_state()
    steps = int(round(t_total_ms / dt_ms))
    t_arr = np.zeros(steps, dtype=np.float64)
    v_d0 = np.zeros(steps, dtype=np.float64)
    v_d1 = np.zeros(steps, dtype=np.float64)
    v_soma = np.zeros(steps, dtype=np.float64)
    m_d0 = np.zeros(steps, dtype=np.float64)
    h_d0 = np.zeros(steps, dtype=np.float64)
    r_d0 = np.zeros(steps, dtype=np.float64)
    ref_d0 = np.zeros(steps, dtype=np.float64)
    pulses_d1 = pulses_d1 or []
    g_ampa = torch.zeros((1, 6), dtype=torch.float64)
    g_nmda = torch.zeros((1, 6), dtype=torch.float64)
    g_gaba = torch.zeros((1, 6), dtype=torch.float64)
    for i in range(steps):
        t = i * dt_ms
        t_arr[i] = t
        g0 = sum(amp for ts, du, amp in pulses_d0 if ts <= t < ts + du)
        g1 = sum(amp for ts, du, amp in pulses_d1 if ts <= t < ts + du)
        g_ampa[0, 0] = g0
        g_ampa[0, 1] = g1
        n.step(g_ampa_nS=g_ampa, g_nmda_nS=g_nmda, g_gaba_a_nS=g_gaba)
        v_d0[i] = float(n.v[0, 0])
        v_d1[i] = float(n.v[0, 1])
        v_soma[i] = float(n.v[0, 2])
        m_d0[i] = float(n.dcaap_m[0, 0])
        h_d0[i] = float(n.dcaap_h[0, 0])
        r_d0[i] = float(n.dcaap_r[0, 0])
        ref_d0[i] = float(n.dcaap_ref[0, 0])
    return dict(t=t_arr, v_d0=v_d0, v_d1=v_d1, v_soma=v_soma, m=m_d0, h=h_d0, r=r_d0, ref=ref_d0)


def measure_variant(name: str, kw: Dict[str, Any]) -> Dict[str, Any]:
    # 1. Single-pulse dynamics (5 ms, 8 nS AMPA at t=10 ms — triggers dCaAP cleanly)
    tr1 = run_dend_trace(kw, [(10.0, 5.0, 8.0)], t_total_ms=100.0)
    t, v = tr1["t"], tr1["v_d0"]
    v_rest = float(v[0])
    idx_pk = int(np.argmax(v))
    v_peak = float(v[idx_pk])
    t_peak = float(t[idx_pk])
    amp_peak = v_peak - v_rest
    above_m45 = np.where(v >= -45.0)[0]
    t_act = float(t[above_m45[0]]) if len(above_m45) > 0 else float("nan")
    dur_m45 = float(len(above_m45) * 0.2)
    half_v = v_rest + 0.5 * amp_peak
    fwhm_ms = float(np.sum(v >= half_v) * 0.2)
    # Repolarization time: first time AFTER peak where v drops <= -55 mV
    post_pk = np.where((t > t_peak) & (v <= -55.0))[0]
    t_repol = float(t[post_pk[0]] - t_peak) if len(post_pk) > 0 else float("nan")
    v_end = float(v[-1])
    latched = bool(v_end > -50.0)
    h_min = float(np.min(tr1["h"]))
    t_h_min = float(t[int(np.argmin(tr1["h"]))])

    # 2. Simultaneous (16 nS on d0 at t=10) vs single (8 nS) -> XOR / anti-coincidence preservation
    tr_sim = run_dend_trace(kw, [(10.0, 5.0, 16.0)], t_total_ms=80.0)
    v_sim_peak = float(np.max(tr_sim["v_d0"]))
    xor_ratio = float((v_peak - v_rest) / max(1e-6, (v_sim_peak - v_rest)))  # >1.0 means anti-coincidence peak at moderate vs strong input

    # 3. Repeated burst & recovery interval (2-pulse at IPI = 15, 25, 40, 60 ms)
    burst = {}
    rec_50_ms = float("nan")
    for ipi in (15.0, 25.0, 40.0, 60.0):
        trb = run_dend_trace(kw, [(10.0, 5.0, 8.0), (10.0 + ipi, 5.0, 8.0)], t_total_ms=110.0)
        tb, vb = trb["t"], trb["v_d0"]
        p1 = float(np.max(vb[(tb >= 10.0) & (tb < 10.0 + ipi - 1.0)]))
        trough = float(np.min(vb[(tb >= 15.0) & (tb <= 10.0 + ipi)]))
        p2 = float(np.max(vb[(tb >= 10.0 + ipi) & (tb <= 10.0 + ipi + 25.0)]))
        p2_prom = p2 - trough  # true distinct second-pulse excursion!
        ratio = float((p2 - v_rest) / max(1e-6, (p1 - v_rest)))
        burst[f"ipi_{int(ipi)}"] = {
            "p1_mV": round(p1, 2),
            "trough_mV": round(trough, 2),
            "p2_mV": round(p2, 2),
            "p2_prominence_mV": round(p2_prom, 2),
            "p2_over_p1": round(ratio, 3),
        }
        if math.isnan(rec_50_ms) and p2_prom >= 0.5 * amp_peak:
            rec_50_ms = ipi

    # 4. Sequential vs Simultaneous across 2 dendrites + Event-Order decoding (A->B vs B->A)
    # A->B: d0 gets 8 nS at t=10, d1 gets 8 nS at t=25; B->A: d1 at t=10, d0 at t=25
    tr_ab = run_dend_trace(kw, [(10.0, 5.0, 8.0)], [(25.0, 5.0, 8.0)], t_total_ms=80.0)
    tr_ba = run_dend_trace(kw, [(25.0, 5.0, 8.0)], [(10.0, 5.0, 8.0)], t_total_ms=80.0)
    tr_ab_sim = run_dend_trace(kw, [(10.0, 5.0, 8.0)], [(10.0, 5.0, 8.0)], t_total_ms=80.0)
    # Temporal order contrast at t in [10, 40] ms vs [40, 80] ms on d0 and d1:
    # A latched dendrite loses early-vs-late window contrast!
    t2 = tr_ab["t"]
    w1 = (t2 >= 10.0) & (t2 < 30.0)
    w2 = (t2 >= 30.0) & (t2 < 60.0)
    # Feature vector = [mean(d0,w1), mean(d0,w2), mean(d1,w1), mean(d1,w2)]
    f_ab = np.array([tr_ab["v_d0"][w1].mean(), tr_ab["v_d0"][w2].mean(), tr_ab["v_d1"][w1].mean(), tr_ab["v_d1"][w2].mean()])
    f_ba = np.array([tr_ba["v_d0"][w1].mean(), tr_ba["v_d0"][w2].mean(), tr_ba["v_d1"][w1].mean(), tr_ba["v_d1"][w2].mean()])
    f_sim = np.array([tr_ab_sim["v_d0"][w1].mean(), tr_ab_sim["v_d0"][w2].mean(), tr_ab_sim["v_d1"][w1].mean(), tr_ab_sim["v_d1"][w2].mean()])
    # Late-window separability (w2 only — where latching kills order info!)
    order_sep_w2_mV = float(np.linalg.norm(f_ab[[1, 3]] - f_ba[[1, 3]]))
    order_sep_2w_mV = float(np.linalg.norm(f_ab - f_ba))
    seq_vs_sim_sep_mV = float(np.linalg.norm(f_ab - f_sim))
    # Peak-only separability (what peak_only sees: max(d0), max(d1) — invariant to order!)
    pk_ab = np.array([tr_ab["v_d0"].max(), tr_ab["v_d1"].max()])
    pk_ba = np.array([tr_ba["v_d0"].max(), tr_ba["v_d1"].max()])
    order_sep_peak_mV = float(np.linalg.norm(pk_ab - pk_ba))

    return {
        "name": name,
        "params": kw,
        "t_act_ms": round(t_act, 2) if not math.isnan(t_act) else None,
        "v_peak_mV": round(v_peak, 2),
        "amp_peak_mV": round(amp_peak, 2),
        "t_peak_ms": round(t_peak, 2),
        "dur_above_m45_ms": round(dur_m45, 2),
        "fwhm_ms": round(fwhm_ms, 2),
        "t_repol_ms": round(t_repol, 2) if not math.isnan(t_repol) else None,
        "v_end_mV": round(v_end, 2),
        "latched": latched,
        "h_min": round(h_min, 3),
        "t_h_min_ms": round(t_h_min, 2),
        "v_sim16_peak_mV": round(v_sim_peak, 2),
        "xor_ratio_8_vs_16": round(xor_ratio, 3),
        "rec_50_ms": rec_50_ms if not math.isnan(rec_50_ms) else None,
        "burst": burst,
        "order_sep_peak_mV": round(order_sep_peak_mV, 3),
        "order_sep_w2_mV": round(order_sep_w2_mV, 3),
        "order_sep_2w_mV": round(order_sep_2w_mV, 3),
        "seq_vs_sim_sep_mV": round(seq_vs_sim_sep_mV, 3),
    }


def main() -> None:
    t0 = time.time()
    variants: List[Tuple[str, Dict[str, Any]]] = [
        ("static_gidon_ref", {}),
        # Individual flags
        ("m_only", dict(dcaap_use_m_kinetics=True)),
        ("h_only", dict(dcaap_use_h_inactivation=True)),
        ("repol_only", dict(dcaap_use_repol_current=True)),
        ("ref_only", dict(dcaap_use_refractory=True)),
        # Combinations
        ("m_plus_h", dict(dcaap_use_m_kinetics=True, dcaap_use_h_inactivation=True)),
        ("m_plus_repol", dict(dcaap_use_m_kinetics=True, dcaap_use_repol_current=True)),
        ("h_plus_repol", dict(dcaap_use_h_inactivation=True, dcaap_use_repol_current=True)),
        ("m_h_repol", dict(dcaap_use_m_kinetics=True, dcaap_use_h_inactivation=True, dcaap_use_repol_current=True)),
        ("m_h_ref", dict(dcaap_use_m_kinetics=True, dcaap_use_h_inactivation=True, dcaap_use_refractory=True)),
        ("all_four", dict(dcaap_use_m_kinetics=True, dcaap_use_h_inactivation=True, dcaap_use_repol_current=True, dcaap_use_refractory=True)),
    ]

    core_results = [measure_variant(n, kw) for n, kw in variants]

    # Controlled one-at-a-time sweeps
    sweeps: Dict[str, List[Dict[str, Any]]] = {}
    sweeps["tau_m_ms"] = [
        measure_variant(f"tau_m={v}", dict(dcaap_use_m_kinetics=True, dcaap_tau_m_ms=v))
        for v in (0.5, 1.0, 2.0, 4.0, 8.0)
    ]
    sweeps["tau_h_inact_ms"] = [
        measure_variant(f"tau_h_inact={v}", dict(dcaap_use_h_inactivation=True, dcaap_tau_h_inact_ms=v))
        for v in (3.0, 5.0, 8.0, 15.0, 30.0)
    ]
    sweeps["tau_h_rec_ms"] = [
        measure_variant(f"tau_h_rec={v}", dict(dcaap_use_h_inactivation=True, dcaap_tau_h_rec_ms=v))
        for v in (10.0, 20.0, 25.0, 40.0, 60.0)
    ]
    sweeps["g_repol_nS"] = [
        measure_variant(f"g_repol={v}", dict(dcaap_use_repol_current=True, dcaap_g_repol_nS=v))
        for v in (1.0, 2.0, 4.0, 6.0, 10.0)
    ]
    sweeps["tau_ref_ms"] = [
        measure_variant(f"tau_ref={v}", dict(dcaap_use_refractory=True, dcaap_tau_ref_ms=v))
        for v in (8.0, 15.0, 20.0, 35.0, 50.0)
    ]

    out = {
        "evidence_attribution": {
            "primary_human_reference": "Gidon et al. (2020), Science 367:83-87 (PMID 31896716) — human L2/3 pyramidal apical dCaAP; graded anti-coincidence (XOR-like) activation with ~ms rise and finite transient duration (does NOT permanently latch).",
            "separate_mechanism_not_conflated": "Gooch et al. (2022) — fast Na+ dendritic spikes (distinct ion channel & kinetics; kept separate).",
            "component_evidence": {
                "m_kinetics": "Supported qualitatively by Gidon 2020 finite dCaAP rise kinetics (~1-3 ms activation); first-order tau_m parameterization is a minimal biophysical approximation.",
                "h_inactivation": "Supported qualitatively by Gidon 2020 finite dCaAP transient duration and Ca2+ channel voltage-dependent inactivation (comparative rodent cortical pyramidal VGCC inactivation; exact human L2/3 VGCC subunit kinetics remain under-constrained).",
                "repol_current": "ENGINEERING HYPOTHESIS — no specific K+ or SK repolarization channel identity is established for human L2/3 dCaAP; parameterized as an explicit opt-in repolarizing conductance.",
                "refractory": "Supported qualitatively by Gidon 2020 repeated-pulse attenuation / recovery dynamics; explicit scalar refractory state ref_d(t) is an engineering hypothesis.",
            },
        },
        "core_variants": core_results,
        "one_at_a_time_sweeps": sweeps,
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_path = Path("docs/validation/V0_8_0_PHASE5C3_WPA4_KINETICS.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"=== WP-A4 Single-Compartment Kinetic dCaAP Characterization ({out['elapsed_s']}s) ===")
    hdr = f"{'Variant':18s} | {'Vpk':6s} | {'tpk':5s} | {'dur45':5s} | {'trep':5s} | {'lat':3s} | {'XOR':5s} | {'rec50':5s} | {'b25_pr':6s} | {'ord_w2':6s} | {'ord_2w':6s} | {'seqSim':6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in core_results:
        trep = f"{r['t_repol_ms']:5.1f}" if r["t_repol_ms"] is not None else "  INF"
        rec = f"{r['rec_50_ms']:5.0f}" if r["rec_50_ms"] is not None else "  INF"
        b25 = r["burst"]["ipi_25"]["p2_prominence_mV"]
        print(
            f"{r['name']:18s} | {r['v_peak_mV']:6.1f} | {r['t_peak_ms']:5.1f} | {r['dur_above_m45_ms']:5.1f} | "
            f"{trep} | {'YES' if r['latched'] else ' no':3s} | {r['xor_ratio_8_vs_16']:5.2f} | {rec} | "
            f"{b25:6.1f} | {r['order_sep_w2_mV']:6.2f} | {r['order_sep_2w_mV']:6.2f} | {r['seq_vs_sim_sep_mV']:6.2f}"
        )


if __name__ == "__main__":
    main()


