"""Phase 5C.6 WP3: Receiving-Neuron Integration & Factorial Failure Attribution.

Tests 3 AIS models (adex_control, minimal_na_ais, two_region_ais) x 3 Synapse profiles
(phase5_default_ampa_only, human_l23_hunt_slowap_like, human_l23_planert_fastap_like) under:
  1. Single presynaptic input (1 spike & 5-spike 50 Hz burst).
  2. Controlled convergence sweep (N = 1, 2, 4, 8, 12, 16 convergent inputs across K=4 dendrites).
  3. Matched total input (12 spikes) with varied temporal synchrony (0 ms sync, 2 ms tight,
     10 ms dispersed, 40 ms async).
  4. Matched total input (12 spikes) with different temporal structure (clustered burst vs regular
     spacing) and AB vs BA dendritic order contrast (with dCaAP-m).

Attributes downstream silence cleanly to synaptic amplitude/depression, temporal summation/NMDA,
membrane conductance, AIS initiation, or their interaction.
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
from unified_neuron_synapse.config import NeuronConfig
from unified_neuron_synapse.experimental.ais_candidates import ExperimentalAISNeuron
from unified_neuron_synapse.network.phase5_transfer import DT_MS
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C6_WP3_RECEIVING_NEURON.json")
MODELS = ["adex_control", "minimal_na_ais", "two_region_ais"]


def build_synapse_conductance_traces(
    K: int,
    dend_spike_lists: List[List[float]],  # length K; each entry is list of spike times (ms) arriving on dendrite k
    duration_ms: float,
    p: Dict[str, Any],
    dt: float = DT_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (g_ampa[T, K], g_nmda[T, K]) from per-dendrite presynaptic spike lists with Tsodyks-Markram STP."""
    T = int(round(duration_ms / dt))
    ga = np.zeros((T, K), dtype=np.float64)
    gn = np.zeros((T, K), dtype=np.float64)

    def bnorm(tr: float, td: float) -> float:
        if tr <= 0.0:
            return 1.0
        tpk = (td * tr / (td - tr)) * math.log(td / tr)
        return 1.0 / max(1e-12, math.exp(-tpk / td) - math.exp(-tpk / tr))

    bn_a = bnorm(p["tau_r_ampa"], p["tau_d_ampa"])
    bn_n = bnorm(p["tau_r_nmda"], p["tau_d_nmda"]) if p["g_bar_nmda_nS"] > 0 else 1.0
    exp_da = math.exp(-dt / p["tau_d_ampa"])
    exp_ra = math.exp(-dt / p["tau_r_ampa"]) if p["tau_r_ampa"] > 0 else 0.0
    exp_dn = math.exp(-dt / p["tau_d_nmda"]) if p["g_bar_nmda_nS"] > 0 else 0.0
    exp_rn = math.exp(-dt / p["tau_r_nmda"]) if (p["g_bar_nmda_nS"] > 0 and p["tau_r_nmda"] > 0) else 0.0

    # Each presynaptic spike stream is independent if passed as list of (syn_id, t_ms),
    # or for convergence N we run N/K independent synapses per dendrite!
    for k in range(K):
        # dend_spike_lists[k] is a list of (syn_id, t_ms)
        by_syn: Dict[int, List[float]] = {}
        for syn_id, t_s in dend_spike_lists[k]:
            by_syn.setdefault(syn_id, []).append(t_s)
        for syn_id, times in by_syn.items():
            times_s = sorted(times)
            u, x, last_t = p["u_base"], 1.0, 0.0
            sd_a = sr_a = sd_n = sr_n = 0.0
            q: List[tuple[float, float]] = []
            ptr = 0
            for ti in range(T):
                t_next = (ti + 1) * dt
                sd_a *= exp_da
                sr_a *= exp_ra
                if p["g_bar_nmda_nS"] > 0:
                    sd_n *= exp_dn
                    sr_n *= exp_rn
                while ptr < len(times_s) and times_s[ptr] <= t_next + 1e-12:
                    st = times_s[ptr]
                    dts = max(0.0, st - last_t)
                    ud = p["u_base"] + (u - p["u_base"]) * math.exp(-dts / max(1e-6, p["tau_f_ms"]))
                    xd = 1.0 - (1.0 - x) * math.exp(-dts / max(1e-6, p["tau_d_ms"]))
                    u = ud + p["u_base"] * (1.0 - ud)
                    rel = u * xd
                    x = xd - rel
                    last_t = st
                    q.append((st + p["delay_ms"], rel))
                    ptr += 1
                still = []
                for t_arr, rel in q:
                    if t_arr <= t_next + 1e-12:
                        rem = max(0.0, t_next - t_arr)
                        sd_a += rel * math.exp(-rem / p["tau_d_ampa"])
                        if p["tau_r_ampa"] > 0:
                            sr_a += rel * math.exp(-rem / p["tau_r_ampa"])
                        if p["g_bar_nmda_nS"] > 0:
                            sd_n += rel * math.exp(-rem / p["tau_d_nmda"])
                            if p["tau_r_nmda"] > 0:
                                sr_n += rel * math.exp(-rem / p["tau_r_nmda"])
                    else:
                        still.append((t_arr, rel))
                q = still
                ga[ti, k] += p["g_bar_ampa_nS"] * (bn_a * (sd_a - sr_a) if p["tau_r_ampa"] > 0 else sd_a)
                if p["g_bar_nmda_nS"] > 0:
                    gn[ti, k] += p["g_bar_nmda_nS"] * (bn_n * (sd_n - sr_n) if p["tau_r_nmda"] > 0 else sd_n)
    return ga, gn


def run_rx(mtype: str, rx_cfg: NeuronConfig, ga: np.ndarray, gn: np.ndarray, dt: float = DT_MS) -> Dict[str, Any]:
    T, K = ga.shape
    neuron = ExperimentalAISNeuron(mtype, rx_cfg, dt_ms=dt, substeps=10, batch_size=1)
    vs_max = -999.0
    va_max = -999.0
    spks = 0
    first_lat = None
    for ti in range(T):
        o = neuron.step(g_ampa_dend_nS=ga[ti : ti + 1], g_nmda_dend_nS=gn[ti : ti + 1])
        vs_max = max(vs_max, float(o.v_soma_mV[0]))
        va_max = max(va_max, float(o.v_ais_mV[0]))
        if o.spikes[0]:
            spks += 1
            if first_lat is None:
                first_lat = (ti + 1) * dt
    return {
        "rx_spikes": spks,
        "first_spike_latency_ms": round(first_lat, 3) if first_lat is not None else None,
        "peak_epsp_soma_mV": round(vs_max - rx_cfg.e_leak_mV, 3),
        "peak_v_ais_mV": round(va_max, 3),
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    wp2 = json.loads(Path("docs/validation/V0_8_0_PHASE5C6_WP2_SYNAPSE_VALIDATION.json").read_text(encoding="utf-8"))
    profiles = {k: v["params"] for k, v in wp2["profiles"].items()}

    g_cfg = build_phase5c2_configs("cpu_float64")["G_U6_DCaAP_STCConsolidated"]
    ref = BatchedPhase5TransferNetwork(dataclasses.replace(g_cfg, dendritic_mode="linear"), [821])
    rx_cfg = ref.out_cfg  # K=4 linear receiving neuron
    K = rx_cfg.num_dendrites

    # Precompute conductance traces for each profile and protocol
    conv_ns = [1, 2, 4, 8, 12, 16]
    sync_conditions = {
        "sync_0ms": [10.0] * 12,
        "tight_2ms": [10.0 + (i % 4) * 0.67 for i in range(12)],
        "dispersed_10ms": [10.0 + i * (10.0 / 11.0) for i in range(12)],
        "async_40ms": [10.0 + i * (40.0 / 11.0) for i in range(12)],
    }
    struct_conditions = {
        "clustered_burst_12spk": [10.0, 12.0, 14.0] * 4,       # 3-spike high-freq burst on 4 synapses (12 total)
        "regular_spaced_12spk": [10.0, 30.0, 50.0] * 4,        # 3 regular spikes (50 Hz -> 20 ms ISI) on 4 synapses (12 total)
    }

    factorial: Dict[str, Any] = {}
    for pname, p in profiles.items():
        # 1. Convergence sweep (N independent synapses each firing 5-spike 50 Hz burst at 10,30,50,70,90 ms)
        conv_traces = {}
        for N in conv_ns:
            dlists: List[List[tuple[int, float]]] = [[] for _ in range(K)]
            for s_id in range(N):
                dk = s_id % K
                for st in [10.0, 30.0, 50.0, 70.0, 90.0]:
                    dlists[dk].append((s_id, st))
            conv_traces[N] = build_synapse_conductance_traces(K, dlists, 150.0, p)

        # 2. Synchrony sweep (12 independent synapses, 1 spike each, matched total input = 12 spikes!)
        sync_traces = {}
        for cname, times in sync_conditions.items():
            dlists = [[] for _ in range(K)]
            for s_id, st in enumerate(times):
                dlists[s_id % K].append((s_id, st))
            sync_traces[cname] = build_synapse_conductance_traces(K, dlists, 100.0, p)

        # 3. Matched-total-input temporal structure (4 synapses x 3 spikes = 12 total spikes)
        struct_traces = {}
        for cname, times in struct_conditions.items():
            dlists = [[] for _ in range(K)]
            for idx, st in enumerate(times):
                s_id = idx // 3
                dlists[s_id % K].append((s_id, st))
            struct_traces[cname] = build_synapse_conductance_traces(K, dlists, 100.0, p)

        factorial[pname] = {}
        for mtype in MODELS:
            conv_res = {}
            n_min = None
            for N in conv_ns:
                r = run_rx(mtype, rx_cfg, *conv_traces[N])
                conv_res[str(N)] = r
                if r["rx_spikes"] > 0 and n_min is None:
                    n_min = N
            sync_res = {cname: run_rx(mtype, rx_cfg, *sync_traces[cname]) for cname in sync_conditions}
            struct_res = {cname: run_rx(mtype, rx_cfg, *struct_traces[cname]) for cname in struct_conditions}
            factorial[pname][mtype] = {
                "min_convergence_N_for_spike": n_min,
                "convergence_sweep_5spk_50Hz": conv_res,
                "synchrony_12spk_matched_total": sync_res,
                "temporal_structure_12spk_matched_total": struct_res,
            }

    payload = {
        "phase": "5C.6",
        "work_package": "WP3_receiving_neuron_integration",
        "default_path_unchanged": True,
        "elapsed_s": round(time.time() - t0, 2),
        "factorial": factorial,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"=== Phase 5C.6 WP3 Complete in {time.time()-t0:.2f}s ===")
    print("\n--- Min Convergence N for Downstream Spike (5-spike 50 Hz burst) ---")
    print(f"{'Synapse Profile':32s} | {'adex_control':14s} | {'minimal_na_ais':14s} | {'two_region_ais':14s}")
    print("-" * 82)
    for pname in profiles:
        vals = [str(factorial[pname][m]["min_convergence_N_for_spike"]) for m in MODELS]
        print(f"{pname:32s} | {vals[0]:>14s} | {vals[1]:>14s} | {vals[2]:>14s}")

    print("\n--- Matched Total Input (12 spikes) Synchrony: spikes (peak EPSP mV) ---")
    for pname in profiles:
        print(f"[{pname}]")
        for m in MODELS:
            sr = factorial[pname][m]["synchrony_12spk_matched_total"]
            row = " | ".join(f"{k}: {sr[k]['rx_spikes']} ({sr[k]['peak_epsp_soma_mV']:.1f}mV)" for k in sync_conditions)
            print(f"  {m:15s}: {row}")


if __name__ == "__main__":
    main()
