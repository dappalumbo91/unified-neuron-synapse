"""Phase 5C.6 WP2: Isolated Synaptic Transmission Validation (No Network Learning).

Tests the existing DynamicSynapseV1 parameters and human-L2/3-grounded profiles on:
  1. Exact postsynaptic input resistance (R_in,soma and R_in,dend) & conductance -> voltage -> R_in map
     across K=2 vs K=4 dendrites, dendritic vs somatic placement, and contact count (1 vs 2).
  2. Why NMDA was inactive in Phase 5C.5: (a) not wired in Phase5TransferNetwork (g_nmda_nS=0),
     and (b) quantitative Mg2+ block B(V) at -71, -60, -50, -40 mV; plus AMPA vs AMPA+NMDA
     unitary EPSP amplitude and decay comparison against Hunt et al. 2022 (AP5: -23% amp, -17% decay, n=7).
  3. Onset latency & variability, deterministic Tsodyks-Markram release reliability limitation.
  4. Paired-pulse ratio (10, 20, 50, 100, 200 ms) and 10-spike train summation (10, 20, 40, 80 Hz)
     across three profiles (explicitly avoiding a single universal target, per Planert 2025/2026):
       - phase5_default_ampa_only (current Phase 5 settings, unchanged)
       - human_l23_hunt_slowap_like (depressing/reliable, AMPA+NMDA, target EPSP ~1.12 mV, PPR ~0.87-0.95)
       - human_l23_planert_fastap_like (facilitating, AMPA+NMDA, target EPSP ~0.55-0.85 mV, PPR ~1.15-1.33)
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
from unified_neuron_synapse.compartments.nonlinearities import nmda_mg_block
from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.network.phase5_transfer import DT_MS
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1

OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C6_WP2_SYNAPSE_VALIDATION.json")


def measure_rin_MOhm(cfg: NeuronConfig, inject_comp: int, dt: float = 0.25) -> float:
    """Measure steady-state input resistance (MOhm) with a -20 pA hyperpolarizing step."""
    n_comp = cfg.num_dendrites + 2
    neuron = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=dt), batch_size=1)
    neuron.reset_state()
    gz = torch.zeros((1, n_comp), dtype=torch.float64)
    ie = torch.zeros((1, n_comp), dtype=torch.float64)
    ie[0, inject_comp] = -20.0
    for _ in range(int(round(200.0 / dt))):
        out = neuron.step(g_ampa_nS=gz, g_nmda_nS=gz, g_gaba_a_nS=gz, i_ext_pA=ie)
    dv = float(out.v_mV[0, inject_comp].item()) - cfg.e_leak_mV
    # R_in (MOhm) = (dV mV / I pA) * 1000
    return round((dv / -20.0) * 1000.0, 2)


def sim_synapse_protocol(
    rx_cfg: NeuronConfig,
    spike_times_ms: List[float],
    duration_ms: float,
    g_bar_ampa_nS: float,
    tau_r_ampa: float,
    tau_d_ampa: float,
    g_bar_nmda_nS: float,
    tau_r_nmda: float,
    tau_d_nmda: float,
    u_base: float,
    tau_f_ms: float,
    tau_d_ms: float,
    delay_ms: float,
    target_comp: int = 0,
    n_contacts: int = 1,
    dt: float = DT_MS,
) -> Dict[str, Any]:
    n_comp = rx_cfg.num_dendrites + 2
    soma_idx = rx_cfg.num_dendrites
    neuron = UnifiedNeuronV1(rx_cfg, SolverConfig(dt_ms=dt), batch_size=1)
    neuron.reset_state()
    T = int(round(duration_ms / dt))

    def biexp_norm(tr: float, td: float) -> float:
        if tr <= 0.0:
            return 1.0
        tpk = (td * tr / (td - tr)) * math.log(td / tr)
        return 1.0 / max(1e-12, math.exp(-tpk / td) - math.exp(-tpk / tr))

    bn_a = biexp_norm(tau_r_ampa, tau_d_ampa)
    bn_n = biexp_norm(tau_r_nmda, tau_d_nmda) if g_bar_nmda_nS > 0.0 else 1.0
    exp_da, exp_ra = math.exp(-dt / tau_d_ampa), (math.exp(-dt / tau_r_ampa) if tau_r_ampa > 0 else 0.0)
    exp_dn = math.exp(-dt / tau_d_nmda) if g_bar_nmda_nS > 0 else 0.0
    exp_rn = math.exp(-dt / tau_r_nmda) if (g_bar_nmda_nS > 0 and tau_r_nmda > 0) else 0.0

    u, x, last_t = u_base, 1.0, 0.0
    sd_a = sr_a = sd_n = sr_n = 0.0
    queue: List[tuple[float, float]] = []
    spk_sorted = sorted(spike_times_ms)
    sp_i = 0

    ga = torch.zeros((1, n_comp), dtype=torch.float64)
    gn = torch.zeros((1, n_comp), dtype=torch.float64)
    gg = torch.zeros((1, n_comp), dtype=torch.float64)
    vs_tr = np.zeros(T, dtype=np.float64)
    vd_tr = np.zeros(T, dtype=np.float64)
    ga_tr = np.zeros(T, dtype=np.float64)
    gn_eff_tr = np.zeros(T, dtype=np.float64)
    rx_spikes = 0

    for ti in range(T):
        t_next = (ti + 1) * dt
        sd_a *= exp_da
        sr_a *= exp_ra
        if g_bar_nmda_nS > 0.0:
            sd_n *= exp_dn
            sr_n *= exp_rn
        while sp_i < len(spk_sorted) and spk_sorted[sp_i] <= t_next + 1e-12:
            st = spk_sorted[sp_i]
            dt_s = max(0.0, st - last_t)
            u_dec = u_base + (u - u_base) * math.exp(-dt_s / max(1e-6, tau_f_ms))
            x_dec = 1.0 - (1.0 - x) * math.exp(-dt_s / max(1e-6, tau_d_ms))
            u = u_dec + u_base * (1.0 - u_dec)
            rel = u * x_dec
            x = x_dec - rel
            last_t = st
            queue.append((st + delay_ms, rel))
            sp_i += 1

        still = []
        for t_arr, rel in queue:
            if t_arr <= t_next + 1e-12:
                rem = max(0.0, t_next - t_arr)
                sd_a += rel * math.exp(-rem / tau_d_ampa)
                if tau_r_ampa > 0:
                    sr_a += rel * math.exp(-rem / tau_r_ampa)
                if g_bar_nmda_nS > 0.0:
                    sd_n += rel * math.exp(-rem / tau_d_nmda)
                    if tau_r_nmda > 0:
                        sr_n += rel * math.exp(-rem / tau_r_nmda)
            else:
                still.append((t_arr, rel))
        queue = still

        g_a = float(n_contacts) * g_bar_ampa_nS * (bn_a * (sd_a - sr_a) if tau_r_ampa > 0 else sd_a)
        g_n = float(n_contacts) * g_bar_nmda_nS * (bn_n * (sd_n - sr_n) if tau_r_nmda > 0 else sd_n) if g_bar_nmda_nS > 0 else 0.0
        ga.zero_()
        gn.zero_()
        ga[0, target_comp] = g_a
        gn[0, target_comp] = g_n
        out = neuron.step(g_ampa_nS=ga, g_nmda_nS=gn, g_gaba_a_nS=gg)
        v = out.v_mV[0].detach().cpu().numpy()
        vd_tr[ti] = float(v[target_comp])
        vs_tr[ti] = float(v[soma_idx])
        ga_tr[ti] = g_a
        b_mg = float(nmda_mg_block(torch.tensor(v[target_comp]), rx_cfg.mg_mM).item())
        gn_eff_tr[ti] = g_n * b_mg
        rx_spikes += int(out.spikes[0].item())

    epsp_s = vs_tr - rx_cfg.e_leak_mV
    epsp_d = vd_tr - rx_cfg.e_leak_mV
    pk = float(epsp_s.max())
    pk_i = int(np.argmax(epsp_s))
    a10 = np.flatnonzero(epsp_s >= 0.1 * pk)
    a90 = np.flatnonzero(epsp_s >= 0.9 * pk)
    a50 = np.flatnonzero(epsp_s >= 0.5 * pk)
    # 1/e decay time from peak
    after_pk = epsp_s[pk_i:]
    below_e = np.flatnonzero(after_pk <= pk / math.e)
    decay_tau = float(below_e[0] * dt) if len(below_e) > 0 else None

    return {
        "peak_g_ampa_nS": round(float(ga_tr.max()), 4),
        "peak_g_nmda_eff_nS": round(float(gn_eff_tr.max()), 4),
        "peak_epsp_target_mV": round(float(epsp_d.max()), 4),
        "peak_epsp_soma_mV": round(pk, 4),
        "onset_latency_10pct_ms": round(float(a10[0] * dt - spike_times_ms[0]), 3) if len(a10) else None,
        "rise_10_90_ms": round(float((a90[0] - a10[0]) * dt), 3) if len(a10) and len(a90) else None,
        "half_width_ms": round(float((a50[-1] - a50[0]) * dt), 3) if len(a50) >= 2 else None,
        "decay_tau_1over_e_ms": round(decay_tau, 3) if decay_tau is not None else None,
        "rx_spikes": rx_spikes,
        "epsp_soma_trace": epsp_s,
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    g_cfg = build_phase5c2_configs("cpu_float64")["G_U6_DCaAP_STCConsolidated"]
    ref = BatchedPhase5TransferNetwork(dataclasses.replace(g_cfg, dendritic_mode="linear"), [821])
    out_cfg = ref.out_cfg
    syn_cfg = ref.syn_cfg

    rx_k2 = NeuronConfig(
        num_dendrites=2, c_dend_pF=out_cfg.c_dend_pF, g_leak_dend_nS=out_cfg.g_leak_dend_nS,
        g_axial_dend_soma_nS=out_cfg.g_axial_dend_soma_nS, g_axial_soma_ais_nS=out_cfg.g_axial_soma_ais_nS,
        e_leak_mV=out_cfg.e_leak_mV, dendritic_mode="linear",
    )
    rx_k4 = dataclasses.replace(rx_k2, num_dendrites=4)

    rin_audit = {
        "rx_K2_soma_MOhm": measure_rin_MOhm(rx_k2, 2),
        "rx_K2_dend0_MOhm": measure_rin_MOhm(rx_k2, 0),
        "rx_K4_soma_MOhm": measure_rin_MOhm(rx_k4, 4),
        "rx_K4_dend0_MOhm": measure_rin_MOhm(rx_k4, 0),
        "human_L23_reference_Rin_MOhm": "Typically ~50-150 MOhm (Mohan 2015 / Planert 2025/2026 e-type dependent; LowRin subtype lower)",
    }

    # Mg2+ block audit across voltages
    mg_audit = {
        "nmda_wired_in_phase5_network": False,
        "root_cause_phase5c5_nmda_inactive": "1) Phase5TransferNetwork and BatchedPhase5TransferNetwork only compute and pass g_ampa_nS (g_nmda_nS is not wired / identically 0). 2) Even when wired, Mg2+ block B(V) at E_leak=-71 mV (mg=1.0 mM) is only 0.0432 (95.7% blocked), rising to 0.1049 at -55 mV and 0.2300 at -40 mV; therefore reproducing Hunt 2022 (~23% AP5 reduction at rest) requires an appropriate dendritic NMDA/AMPA conductance ratio (e.g., g_bar_nmda/g_bar_ampa ~ 1.5-2.5) so local dendritic EPSP partially relieves Mg2+ block.",
        "mg_mM": rx_k2.mg_mM,
        "B_of_V": {
            f"{v}mV": round(float(nmda_mg_block(torch.tensor(float(v)), rx_k2.mg_mM).item()), 4)
            for v in [-71, -65, -60, -55, -50, -40, -30, 0]
        },
    }

    # Matched-condition conductance -> voltage -> R_in sweep (K=2 vs K=4, dendrite vs soma, 1 vs 2 contacts)
    matched_cond_rows = []
    for k_lbl, rcfg, s_idx in [("K2_dend", rx_k2, 0), ("K2_soma", rx_k2, 2), ("K4_dend", rx_k4, 0), ("K4_soma", rx_k4, 4)]:
        for n_c in [1, 2]:
            r = sim_synapse_protocol(
                rcfg, [5.0], 80.0, syn_cfg.g_bar_nS, syn_cfg.tau_rise_ms, syn_cfg.tau_decay_ms,
                0.0, 2.0, 60.0, syn_cfg.u_baseline, syn_cfg.tau_f_ms, syn_cfg.tau_d_ms, syn_cfg.delay_ms,
                target_comp=s_idx, n_contacts=n_c,
            )
            r.pop("epsp_soma_trace")
            matched_cond_rows.append({"condition": k_lbl, "n_contacts": n_c, **r})

    # Three distinct synapse profiles (NO single universal target, per Planert 2025/2026)
    profiles = {
        "phase5_default_ampa_only": {
            "provenance": "engineering_assumption (unchanged Phase 5 default)",
            "g_bar_ampa_nS": syn_cfg.g_bar_nS, "tau_r_ampa": syn_cfg.tau_rise_ms, "tau_d_ampa": syn_cfg.tau_decay_ms,
            "g_bar_nmda_nS": 0.0, "tau_r_nmda": 2.0, "tau_d_nmda": 60.0,
            "u_base": syn_cfg.u_baseline, "tau_f_ms": syn_cfg.tau_f_ms, "tau_d_ms": syn_cfg.tau_d_ms, "delay_ms": syn_cfg.delay_ms,
        },
        "human_l23_hunt_slowap_like": {
            "provenance": "direct_human target (Hunt 2022 median 1.12 mV, 1.5 ms onset, ~31 ms decay, ~23% NMDA; Planert 2025/2026 SlowAP depressing PPR ~0.87-0.95); conductance scaled to K=4 R_in (engineering_assumption)",
            "g_bar_ampa_nS": 2.4, "tau_r_ampa": 0.5, "tau_d_ampa": 6.0,
            "g_bar_nmda_nS": 4.8, "tau_r_nmda": 2.0, "tau_d_nmda": 60.0,
            "u_base": 0.25, "tau_f_ms": 30.0, "tau_d_ms": 80.0, "delay_ms": 1.1,
        },
        "human_l23_planert_fastap_like": {
            "provenance": "direct_human target (Planert 2025/2026 FastAP/LowRin facilitating PPR 1.15-1.33, EPSP 0.55-0.85 mV); conductance scaled to K=4 R_in (engineering_assumption)",
            "g_bar_ampa_nS": 2.6, "tau_r_ampa": 0.5, "tau_d_ampa": 5.0,
            "g_bar_nmda_nS": 3.5, "tau_r_nmda": 2.0, "tau_d_nmda": 60.0,
            "u_base": 0.14, "tau_f_ms": 160.0, "tau_d_ms": 50.0, "delay_ms": 1.1,
        },
    }

    profile_results: Dict[str, Any] = {}
    for pname, p in profiles.items():
        # Unitary EPSP (AMPA+NMDA) and AP5 ablation (AMPA-only) on K=4 dendrite
        u_full = sim_synapse_protocol(
            rx_k4, [5.0], 150.0, p["g_bar_ampa_nS"], p["tau_r_ampa"], p["tau_d_ampa"],
            p["g_bar_nmda_nS"], p["tau_r_nmda"], p["tau_d_nmda"],
            p["u_base"], p["tau_f_ms"], p["tau_d_ms"], p["delay_ms"], target_comp=0, n_contacts=1,
        )
        u_full.pop("epsp_soma_trace")
        u_ap5 = sim_synapse_protocol(
            rx_k4, [5.0], 150.0, p["g_bar_ampa_nS"], p["tau_r_ampa"], p["tau_d_ampa"],
            0.0, p["tau_r_nmda"], p["tau_d_nmda"],
            p["u_base"], p["tau_f_ms"], p["tau_d_ms"], p["delay_ms"], target_comp=0, n_contacts=1,
        )
        u_ap5.pop("epsp_soma_trace")
        nmda_amp_pct = round(100.0 * (u_full["peak_epsp_soma_mV"] - u_ap5["peak_epsp_soma_mV"]) / max(1e-9, u_full["peak_epsp_soma_mV"]), 2)
        nmda_dec_pct = (
            round(100.0 * (u_full["decay_tau_1over_e_ms"] - u_ap5["decay_tau_1over_e_ms"]) / max(1e-9, u_full["decay_tau_1over_e_ms"]), 2)
            if (u_full["decay_tau_1over_e_ms"] and u_ap5["decay_tau_1over_e_ms"]) else 0.0
        )

        # PPR sweep (10, 20, 50, 100, 200 ms)
        ppr_rows = []
        for isi in [10.0, 20.0, 50.0, 100.0, 200.0]:
            tr_pp = sim_synapse_protocol(
                rx_k4, [5.0, 5.0 + isi], 120.0 + isi, p["g_bar_ampa_nS"], p["tau_r_ampa"], p["tau_d_ampa"],
                p["g_bar_nmda_nS"], p["tau_r_nmda"], p["tau_d_nmda"],
                p["u_base"], p["tau_f_ms"], p["tau_d_ms"], p["delay_ms"], target_comp=0,
            )["epsp_soma_trace"]
            tr_1 = sim_synapse_protocol(
                rx_k4, [5.0], 120.0 + isi, p["g_bar_ampa_nS"], p["tau_r_ampa"], p["tau_d_ampa"],
                p["g_bar_nmda_nS"], p["tau_r_nmda"], p["tau_d_nmda"],
                p["u_base"], p["tau_f_ms"], p["tau_d_ms"], p["delay_ms"], target_comp=0,
            )["epsp_soma_trace"]
            e1 = float(tr_1.max())
            e2 = float(np.max(tr_pp - tr_1))
            ppr_rows.append({"isi_ms": isi, "epsp1_mV": round(e1, 4), "epsp2_isolated_mV": round(e2, 4), "ppr": round(e2 / max(1e-9, e1), 4)})

        # 10-spike train summation across 10, 20, 40, 80 Hz
        train_rows = []
        for freq in [10.0, 20.0, 40.0, 80.0]:
            isi = 1000.0 / freq
            spks = [5.0 + i * isi for i in range(10)]
            rt = sim_synapse_protocol(
                rx_k4, spks, spks[-1] + 80.0, p["g_bar_ampa_nS"], p["tau_r_ampa"], p["tau_d_ampa"],
                p["g_bar_nmda_nS"], p["tau_r_nmda"], p["tau_d_nmda"],
                p["u_base"], p["tau_f_ms"], p["tau_d_ms"], p["delay_ms"], target_comp=0,
            )
            rt.pop("epsp_soma_trace")
            train_rows.append({"freq_hz": freq, "peak_epsp_soma_mV": rt["peak_epsp_soma_mV"], "summation_ratio_over_unitary": round(rt["peak_epsp_soma_mV"] / max(1e-9, u_full["peak_epsp_soma_mV"]), 3)})

        profile_results[pname] = {
            "params": p,
            "unitary_epsp_K4_dend": u_full,
            "ap5_ampa_only_K4_dend": u_ap5,
            "nmda_amp_contribution_pct": nmda_amp_pct,
            "nmda_decay_contribution_pct": nmda_dec_pct,
            "deterministic_failure_rate": 0.0,
            "deterministic_latency_sd_ms": 0.0,
            "tsodyks_markram_limitation": "Deterministic Tsodyks-Markram emits continuous release expectation u*x (0% trial-level failure, 0 ms latency jitter); stochastic quantal release is required if trial-to-trial failures are modeled.",
            "ppr_sweep": ppr_rows,
            "train_10spk_summation": train_rows,
        }

    payload = {
        "phase": "5C.6",
        "work_package": "WP2_synapse_validation",
        "default_path_unchanged": True,
        "elapsed_s": round(time.time() - t0, 2),
        "input_resistance_audit": rin_audit,
        "nmda_audit": mg_audit,
        "matched_condition_g_to_V_map": matched_cond_rows,
        "human_references": {
            "Hunt_2022_PMID_35802476": {"median_EPSP_mV": 1.12, "onset_latency_ms": 1.5, "decay_ms": 31.0, "AP5_amp_reduction_pct": 23.0, "AP5_decay_reduction_pct": 17.0, "AP5_n": 7, "human_failure_rate": 0.0},
            "Planert_2025_2026": {"per_type_EPSP_mV": "0.31-1.14", "per_type_PPR": "0.87-1.33", "note": "Cell-type specific; argues against a single universal synapse target."},
            "Olah_2025": {"synaptic_latency_ms": 1.1},
        },
        "profiles": profile_results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"=== Phase 5C.6 WP2 Complete in {time.time()-t0:.2f}s ===")
    print("R_in audit (MOhm):", rin_audit)
    print("Mg2+ B(V):", mg_audit["B_of_V"])
    print("Matched-condition unitary EPSP (Phase5 default g_bar=4.0 nS):")
    for r in matched_cond_rows:
        print(f"  {r['condition']:8s} n={r['n_contacts']}: EPSP_soma={r['peak_epsp_soma_mV']:.3f} mV, EPSP_target={r['peak_epsp_target_mV']:.3f} mV, onset={r['onset_latency_10pct_ms']}ms, decay={r['decay_tau_1over_e_ms']}ms")
    for pname, pr in profile_results.items():
        u = pr["unitary_epsp_K4_dend"]
        print(f"\n[{pname}] EPSP_soma={u['peak_epsp_soma_mV']:.3f} mV | onset={u['onset_latency_10pct_ms']}ms | decay={u['decay_tau_1over_e_ms']}ms | NMDA_amp={pr['nmda_amp_contribution_pct']}% | NMDA_dec={pr['nmda_decay_contribution_pct']}%")
        print("  PPR (10/20/50/100/200ms):", [(x["isi_ms"], x["ppr"]) for x in pr["ppr_sweep"]])
        print("  10-spk train summation  :", [(x["freq_hz"], x["peak_epsp_soma_mV"], x["summation_ratio_over_unitary"]) for x in pr["train_10spk_summation"]])


if __name__ == "__main__":
    main()
