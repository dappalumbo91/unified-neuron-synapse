"""Phase 5C.6 WP4: Computational Utility (Track B) — Replay of P3-H & Original P3 Inputs.

Replays the exact trained P3H_Dev_L1 and P3_TemporalSequence_OrderTransfer synaptic conductance
streams (dev seeds 821-825; confirmation seeds 901-910 strictly locked) through:
  - adex_control (existing default AdEx AIS, unchanged)
  - minimal_na_ais (minimal conductance-based Na+/K+ AIS)
  - two_region_ais (proximal NaV1.2 / distal NaV1.6 + Kv1 AIS)
  - conventional baselines: (1) direct 4-window input ridge classifier, (2) leaky-integrator rate readout

Evaluates both Task A and Task B across all pathway stages (dendrite, soma, AIS voltage,
AIS spike count, AIS spike timing, downstream synapse/receiving neuron), plus spike count/timing
distributions, runtime (ms/trial), memory (tracemalloc KB), and parameter/state counts.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.experimental.ais_candidates import ExperimentalAISNeuron
from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    NUM_CHANNELS,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [821, 822, 823, 824, 825]
PAIRS = ["P3H_Dev_L1", "P3_TemporalSequence_OrderTransfer"]
MODELS = ["adex_control", "minimal_na_ais", "two_region_ais"]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C6_WP4_COMPUTATIONAL_UTILITY.json")


def ridge_eval(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, lam: float = 1.0) -> Tuple[float, float]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A_tr = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    A_te = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    y_pm = 2.0 * y_tr - 1.0
    reg = lam * np.eye(A_tr.shape[1])
    reg[-1, -1] = 1e-6
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_pm)
    preds = (A_te @ w >= 0.0).astype(np.int64)
    acc = float(np.mean(preds == y_te))
    mi = 0.0
    n = float(len(y_te))
    for yv in (0, 1):
        for pv in (0, 1):
            c = float(np.sum((y_te == yv) & (preds == pv)))
            if c > 0.0:
                py = float(np.sum(y_te == yv)) / n
                pp = float(np.sum(preds == pv)) / n
                pxy = c / n
                mi += pxy * math.log2(pxy / max(1e-12, py * pp))
    return acc, mi


def extract_synaptic_g_ampa_streams(
    bnet: BatchedPhase5TransferNetwork,
    trial_lists: List[List[Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact Stage-2 dendritic g_AMPA streams [T, B, N, num_out, K], input spikes, and labels."""
    B = bnet.B
    N = len(trial_lists[0])
    M = B * N
    td, dev = bnet.dtype, bnet.device
    K, num_out, E, dt = bnet.K, bnet.num_out, bnet.E, DT_MS
    T = trial_lists[0][0].spikes.shape[0]
    flat_trials = [trial_lists[b][n] for b in range(B) for n in range(N)]
    m_to_b = [b for b in range(B) for _ in range(N)]

    wb_np = bnet.w.detach().cpu().numpy()[m_to_b].copy()
    if bnet.routing_logits is not None:
        z = bnet.routing_logits[m_to_b] / max(1e-6, bnet.cfg.routing_temp)
        z = z - np.max(z, axis=-1, keepdims=True)
        e_z = np.exp(z)
        rp = e_z / np.sum(e_z, axis=-1, keepdims=True)
        wb_np = wb_np * (float(K) * rp[:, bnet._edge_pre_ch_np, bnet._edge_dend_idx_np])
    w_eff = torch.tensor(wb_np, dtype=td, device=dev)

    sp_in = np.stack([ex.spikes.astype(np.float64) for ex in flat_trials], axis=1)
    sp_in_perm = np.zeros_like(sp_in)
    for mi in range(M):
        perm = bnet.channel_perms[m_to_b[mi]]
        for ch in range(NUM_CHANNELS):
            sp_in_perm[:, mi, perm[ch]] = sp_in[:, mi, ch]
    sp_t = torch.tensor(sp_in_perm, dtype=td, device=dev)

    v_in = torch.full((M, NUM_CHANNELS), bnet.in_cfg.e_leak_mV, dtype=td, device=dev)
    ref_in = torch.zeros((M, NUM_CHANNELS), dtype=td, device=dev)
    u = torch.full((M, E), bnet.syn_cfg.u_baseline, dtype=td, device=dev)
    x = torch.ones((M, E), dtype=td, device=dev)
    last_stp = torch.zeros((M, E), dtype=td, device=dev)
    s_decay = torch.zeros((M, E), dtype=td, device=dev)
    sw_decay = torch.zeros((M, E), dtype=td, device=dev)
    s_rise = torch.zeros((M, E), dtype=td, device=dev)
    sw_rise = torch.zeros((M, E), dtype=td, device=dev)
    Q = bnet.Q
    q_t_arr = torch.zeros((M, E, Q), dtype=td, device=dev)
    q_rel = torch.zeros((M, E, Q), dtype=td, device=dev)
    q_wcap = torch.zeros((M, E, Q), dtype=td, device=dev)
    q_valid = torch.zeros((M, E, Q), dtype=torch.bool, device=dev)
    q_ptr = torch.zeros((M, E), dtype=torch.long, device=dev)

    exp_d = math.exp(-dt / bnet.syn_cfg.tau_decay_ms)
    has_r = bnet.syn_cfg.tau_rise_ms > 0.0
    exp_r = math.exp(-dt / bnet.syn_cfg.tau_rise_ms) if has_r else 0.0
    bn = bnet._biexp_norm
    g_bar = bnet.syn_cfg.g_bar_nS
    m_idx = torch.arange(M, device=dev).unsqueeze(1).expand(M, E)
    e_idx = torch.arange(E, device=dev).unsqueeze(0).expand(M, E)

    g_out_all = np.zeros((T, M, num_out, K), dtype=np.float64)
    for ti in range(T):
        t_next = (ti + 1) * dt
        s_decay = s_decay * exp_d
        sw_decay = sw_decay * exp_d
        if has_r:
            s_rise = s_rise * exp_r
            sw_rise = sw_rise * exp_r
        due = q_valid & (q_t_arr <= t_next + 1e-12)
        rem = torch.clamp(t_next - q_t_arr, min=0.0)
        fd = torch.exp(-rem / bnet.syn_cfg.tau_decay_ms)
        s_decay = s_decay + torch.where(due, q_rel * fd, 0.0).sum(dim=-1)
        sw_decay = sw_decay + torch.where(due, q_rel * q_wcap * fd, 0.0).sum(dim=-1)
        if has_r:
            fr = torch.exp(-rem / bnet.syn_cfg.tau_rise_ms)
            s_rise = s_rise + torch.where(due, q_rel * fr, 0.0).sum(dim=-1)
            sw_rise = sw_rise + torch.where(due, q_rel * q_wcap * fr, 0.0).sum(dim=-1)
        q_valid = q_valid & (~due)
        sw_eff = bn * (sw_decay - sw_rise) if has_r else sw_decay
        g_ampa_out = torch.matmul(g_bar * sw_eff, bnet._edge_to_out_comp).view(M, num_out, bnet.n_comp_out)
        g_out_all[ti] = g_ampa_out[:, :, :K].detach().cpu().numpy()

        is_ref = ref_in > 0.0
        v_next = (bnet.in_cfg.c_soma_pF / dt * v_in + bnet.in_cfg.g_leak_soma_nS * bnet.in_cfg.e_leak_mV + sp_t[ti] * bnet.input_current_pA) / (bnet.in_cfg.c_soma_pF / dt + bnet.in_cfg.g_leak_soma_nS)
        v_in = torch.where(is_ref, torch.full_like(v_in, bnet.in_cfg.v_reset_ais_mV), v_next)
        spk_in = (~is_ref) & (v_in >= bnet.in_cfg.v_thresh_ais_mV)
        v_in = torch.where(spk_in, torch.full_like(v_in, bnet.in_cfg.v_reset_ais_mV), v_in)
        ref_in = torch.where(spk_in, torch.full_like(ref_in, bnet.in_cfg.t_ref_ms), torch.clamp(ref_in - dt, min=0.0))

        pre_e = spk_in[:, bnet.edge_pre_ch]
        if pre_e.any():
            dts = torch.clamp(t_next - last_stp, min=0.0)
            ud = bnet.syn_cfg.u_baseline + (u - bnet.syn_cfg.u_baseline) * torch.exp(-dts / max(1e-6, bnet.syn_cfg.tau_f_ms))
            xd = 1.0 - (1.0 - x) * torch.exp(-dts / max(1e-6, bnet.syn_cfg.tau_d_ms))
            un = ud + bnet.syn_cfg.u_baseline * (1.0 - ud)
            rel = un * xd
            u = torch.where(pre_e, un, u)
            x = torch.where(pre_e, xd - rel, x)
            last_stp = torch.where(pre_e, torch.full_like(last_stp, t_next), last_stp)
            slot = q_ptr
            q_t_arr[m_idx, e_idx, slot] = torch.where(pre_e, torch.full_like(rel, t_next + bnet.syn_cfg.delay_ms), q_t_arr[m_idx, e_idx, slot])
            q_rel[m_idx, e_idx, slot] = torch.where(pre_e, rel, q_rel[m_idx, e_idx, slot])
            q_wcap[m_idx, e_idx, slot] = torch.where(pre_e, w_eff, q_wcap[m_idx, e_idx, slot])
            q_valid[m_idx, e_idx, slot] = torch.where(pre_e, torch.ones_like(pre_e), q_valid[m_idx, e_idx, slot])
            q_ptr = torch.where(pre_e, (q_ptr + 1) % Q, q_ptr)

    labels = np.array([[int(trial_lists[b][n].label) for n in range(N)] for b in range(B)], dtype=np.int64)
    return g_out_all.reshape(T, B, N, num_out, K), sp_in.reshape(T, B, N, NUM_CHANNELS), labels


def replay_ais_candidate(
    mtype: str,
    out_cfg: Any,
    g_streams: np.ndarray,  # [T, B, N, num_out, K]
    syn_rx_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Replay Stage-2 conductance streams through one AIS candidate + downstream receiving neuron."""
    T, B, N, num_out, K = g_streams.shape
    M_out = B * N * num_out
    g_flat = g_streams.reshape(T, M_out, K)
    dt = DT_MS
    q = T // 4

    tracemalloc.start()
    t0 = time.perf_counter()
    neuron = ExperimentalAISNeuron(mtype, out_cfg, dt_ms=dt, substeps=8, batch_size=M_out)
    vd_tr = np.zeros((T, M_out, K), dtype=np.float64)
    vs_tr = np.zeros((T, M_out), dtype=np.float64)
    va_tr = np.zeros((T, M_out), dtype=np.float64)
    sp_tr = np.zeros((T, M_out), dtype=np.float64)

    for ti in range(T):
        o = neuron.step(g_ampa_dend_nS=g_flat[ti])
        vd_tr[ti] = o.v_dend_mV
        vs_tr[ti] = o.v_soma_mV
        va_tr[ti] = o.v_ais_mV
        sp_tr[ti] = o.spikes.astype(np.float64)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Downstream receiving neuron (1-to-1 per output neuron onto K=4 linear rx neuron using matched AIS & human_l23_hunt_slowap_like)
    M_tr = B * N
    sp_bn = sp_tr.reshape(T, M_tr, num_out)
    rx_cfg = dataclasses.replace(out_cfg, dendritic_mode="linear")
    rx_neuron = ExperimentalAISNeuron(mtype, rx_cfg, dt_ms=dt, substeps=8, batch_size=M_tr)
    p = syn_rx_params
    exp_da = math.exp(-dt / p["tau_d_ampa"])
    exp_dn = math.exp(-dt / p["tau_d_nmda"])
    u_r = np.full((M_tr, num_out), p["u_base"], dtype=np.float64)
    x_r = np.ones((M_tr, num_out), dtype=np.float64)
    last_r = np.zeros((M_tr, num_out), dtype=np.float64)
    sa_r = np.zeros((M_tr, num_out), dtype=np.float64)
    sn_r = np.zeros((M_tr, num_out), dtype=np.float64)

    rx_ga_tr = np.zeros((T, M_tr, num_out), dtype=np.float64)
    rx_vs_tr = np.zeros((T, M_tr), dtype=np.float64)
    rx_spk_cnt = np.zeros((M_tr,), dtype=np.float64)
    ga_in = np.zeros((M_tr, K), dtype=np.float64)
    gn_in = np.zeros((M_tr, K), dtype=np.float64)

    for ti in range(T):
        t_next = (ti + 1) * dt
        sa_r *= exp_da
        sn_r *= exp_dn
        spk_now = sp_bn[ti] > 0.5
        if np.any(spk_now):
            dts = np.maximum(0.0, t_next - last_r)
            ud = p["u_base"] + (u_r - p["u_base"]) * np.exp(-dts / max(1e-6, p["tau_f_ms"]))
            xd = 1.0 - (1.0 - x_r) * np.exp(-dts / max(1e-6, p["tau_d_ms"]))
            un = ud + p["u_base"] * (1.0 - ud)
            rel = np.where(spk_now, un * xd, 0.0)
            u_r = np.where(spk_now, un, u_r)
            x_r = np.where(spk_now, xd - rel, x_r)
            last_r = np.where(spk_now, t_next, last_r)
            sa_r += rel
            sn_r += rel
        g_a = p["g_bar_ampa_nS"] * sa_r
        g_n = p["g_bar_nmda_nS"] * sn_r
        rx_ga_tr[ti] = g_a
        ga_in[:, :num_out] = g_a
        gn_in[:, :num_out] = g_n
        ro = rx_neuron.step(g_ampa_dend_nS=ga_in, g_nmda_dend_nS=gn_in)
        rx_vs_tr[ti] = ro.v_soma_mV
        rx_spk_cnt += ro.spikes.astype(np.float64)

    # Reshape to [T, B, N, ...] and build stage features per seed
    vd_b = vd_tr.reshape(T, B, N, num_out, K)
    vs_b = vs_tr.reshape(T, B, N, num_out)
    va_b = va_tr.reshape(T, B, N, num_out)
    sp_b = sp_tr.reshape(T, B, N, num_out)
    rga_b = rx_ga_tr.reshape(T, B, N, num_out)
    rvs_b = rx_vs_tr.reshape(T, B, N)
    rsp_b = rx_spk_cnt.reshape(B, N)

    feats_by_b: List[Dict[str, np.ndarray]] = []
    stats_by_b: List[Dict[str, float]] = []
    for b in range(B):
        sp_cnt = sp_b[:, b].sum(0)  # [N, num_out]
        first_lat = np.full((N, num_out), T * dt, dtype=np.float64)
        for ni in range(N):
            for oi in range(num_out):
                idx = np.flatnonzero(sp_b[:, b, ni, oi] > 0.5)
                if len(idx) > 0:
                    first_lat[ni, oi] = float(idx[0] * dt)
        sp_4w = np.concatenate([sp_b[i * q : (i + 1) * q, b].sum(0) for i in range(4)], axis=1)
        feats_by_b.append({
            "s3_dend_4w": np.concatenate([vd_b[i * q : (i + 1) * q, b].mean(0).reshape(N, -1) for i in range(4)], axis=1),
            "s4_soma_4w": np.concatenate([vs_b[i * q : (i + 1) * q, b].mean(0) for i in range(4)], axis=1),
            "s5_ais_v_4w": np.concatenate([va_b[i * q : (i + 1) * q, b].mean(0) for i in range(4)], axis=1),
            "s6_ais_count_pop": sp_cnt,
            "s6_ais_timing_pop": np.concatenate([sp_4w, first_lat], axis=1),
            "s8_rx_gampa_4w": np.concatenate([rga_b[i * q : (i + 1) * q, b].mean(0) for i in range(4)], axis=1),
            "s8_rx_vsoma_4w": np.stack([rvs_b[i * q : (i + 1) * q, b].mean(0) for i in range(4)], axis=1),
            "s8_rx_spikes": rsp_b[b][:, None],
        })
        tot_sp = sp_cnt.sum(axis=1)
        stats_by_b.append({
            "mean_ais_spikes_per_trial": float(tot_sp.mean()),
            "frac_silent_trials": float(np.mean(tot_sp == 0)),
            "mean_first_latency_ms": float(first_lat[first_lat < T * dt].mean()) if np.any(first_lat < T * dt) else None,
            "mean_rx_spikes_per_trial": float(rsp_b[b].mean()),
        })

    return {
        "feats_by_b": feats_by_b,
        "stats_by_b": stats_by_b,
        "ms_per_trial": round(elapsed_ms / max(1, B * N), 3),
        "peak_mem_kb": round(peak_mem_bytes / 1024.0, 1),
        "n_ais_params": neuron.n_ais_params,
        "n_ais_states": neuron.n_ais_states,
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    wp2 = json.loads(Path("docs/validation/V0_8_0_PHASE5C6_WP2_SYNAPSE_VALIDATION.json").read_text(encoding="utf-8"))
    rx_syn = wp2["profiles"]["human_l23_hunt_slowap_like"]["params"]
    base = build_phase5c2_configs("cpu_float64")["G_U6_DCaAP_STCConsolidated"]

    all_out: Dict[str, Any] = {}
    for pair in PAIRS:
        all_out[pair] = {}
        bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
        dsets = [generate_pair_dataset(pair, sb) for sb in bundles]

        for rmode in ["fixed", "learned"]:
            cfg = dataclasses.replace(base, dendritic_mode="gidon_dcaap", routing_mode=rmode, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)
            bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed for sb in bundles])
            for i in range(len(dsets[0]["train_a"])):
                bnet.run_trial_batch([ds["train_a"][i] for ds in dsets], learn=True)
            g_tr_a, inp_tr_a, y_tr_a = extract_synaptic_g_ampa_streams(bnet, [ds["train_a"] for ds in dsets])
            g_te_a, inp_te_a, y_te_a = extract_synaptic_g_ampa_streams(bnet, [ds["test_a"] for ds in dsets])

            bnet.consolidate_routing()
            bnet.consolidate_weights()
            for i in range(len(dsets[0]["train_b"])):
                bnet.run_trial_batch([ds["train_b"][i] for ds in dsets], learn=True)
            g_tr_b, inp_tr_b, y_tr_b = extract_synaptic_g_ampa_streams(bnet, [ds["train_b"] for ds in dsets])
            g_te_b, inp_te_b, y_te_b = extract_synaptic_g_ampa_streams(bnet, [ds["test_b"] for ds in dsets])

            # Conventional baselines: 1) direct 4w input ridge, 2) leaky-integrator exponential trace on g_AMPA
            T = inp_tr_b.shape[0]
            q = T // 4
            base_in_b = [ridge_eval(
                np.concatenate([inp_tr_b[i*q:(i+1)*q, b].sum(0) for i in range(4)], axis=1), y_tr_b[b],
                np.concatenate([inp_te_b[i*q:(i+1)*q, b].sum(0) for i in range(4)], axis=1), y_te_b[b],
            )[0] for b in range(len(SEEDS))]
            # Simple leaky-integrator rate baseline (tau=20ms low-pass on summed g_AMPA)
            def leaky_feat(g_arr: np.ndarray, b_i: int) -> np.ndarray:
                # g_arr: [T, B, N, num_out, K]
                x = g_arr[:, b_i].sum(axis=-1)  # [T, N, num_out]
                y = np.zeros_like(x)
                alpha = math.exp(-DT_MS / 20.0)
                for ti in range(1, T):
                    y[ti] = alpha * y[ti - 1] + (1.0 - alpha) * x[ti]
                return np.concatenate([y[i*q:(i+1)*q].mean(0) for i in range(4)], axis=1)
            base_li_b = [ridge_eval(leaky_feat(g_tr_b, b), y_tr_b[b], leaky_feat(g_te_b, b), y_te_b[b])[0] for b in range(len(SEEDS))]

            mode_res: Dict[str, Any] = {
                "conventional_baselines_task_b": {
                    "direct_input_4w_ridge_acc": round(float(np.mean(base_in_b)), 4),
                    "leaky_integrator_rate_4w_acc": round(float(np.mean(base_li_b)), 4),
                },
                "candidates": {},
            }

            for mtype in MODELS:
                ra_tr = replay_ais_candidate(mtype, bnet.out_cfg, g_tr_a, rx_syn)
                ra_te = replay_ais_candidate(mtype, bnet.out_cfg, g_te_a, rx_syn)
                rb_tr = replay_ais_candidate(mtype, bnet.out_cfg, g_tr_b, rx_syn)
                rb_te = replay_ais_candidate(mtype, bnet.out_cfg, g_te_b, rx_syn)

                def eval_stages(r_tr, y_tr, r_te, y_te):
                    out_s = {}
                    per_seed_s = []
                    for st in r_tr["feats_by_b"][0]:
                        accs, mis = [], []
                        for b in range(len(SEEDS)):
                            a, m = ridge_eval(r_tr["feats_by_b"][b][st], y_tr[b], r_te["feats_by_b"][b][st], y_te[b])
                            accs.append(a); mis.append(m)
                        out_s[st] = {"acc_mean": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs, ddof=1)), 4), "mi_bits_mean": round(float(np.mean(mis)), 4)}
                    for b, s in enumerate(SEEDS):
                        per_seed_s.append({"seed": s, **r_te["stats_by_b"][b]})
                    return out_s, per_seed_s

                st_a, ps_a = eval_stages(ra_tr, y_tr_a, ra_te, y_te_a)
                st_b, ps_b = eval_stages(rb_tr, y_tr_b, rb_te, y_te_b)

                mode_res["candidates"][mtype] = {
                    "n_ais_params": rb_te["n_ais_params"],
                    "n_ais_states": rb_te["n_ais_states"],
                    "ms_per_trial": rb_te["ms_per_trial"],
                    "peak_mem_kb": rb_te["peak_mem_kb"],
                    "task_a_stages": st_a,
                    "task_b_stages": st_b,
                    "task_b_stats_mean": {
                        "mean_ais_spikes_per_trial": round(float(np.mean([x["mean_ais_spikes_per_trial"] for x in ps_b])), 3),
                        "frac_silent_trials": round(float(np.mean([x["frac_silent_trials"] for x in ps_b])), 4),
                        "mean_rx_spikes_per_trial": round(float(np.mean([x["mean_rx_spikes_per_trial"] for x in ps_b])), 3),
                    },
                    "task_b_per_seed_stats": ps_b,
                }
            all_out[pair][f"dcaap_m_{rmode}"] = mode_res

    payload = {
        "phase": "5C.6",
        "work_package": "WP4_computational_utility",
        "seeds": SEEDS,
        "confirmation_seeds_locked": "901-910 untouched",
        "default_path_unchanged": True,
        "elapsed_s": round(time.time() - t0, 2),
        "results": all_out,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"=== Phase 5C.6 WP4 Complete in {time.time()-t0:.1f}s ===")
    for pair in PAIRS:
        for cfg_lbl, mres in all_out[pair].items():
            print(f"\n--- {pair} | {cfg_lbl} (Baselines B: input_4w={mres['conventional_baselines_task_b']['direct_input_4w_ridge_acc']}, leaky_int={mres['conventional_baselines_task_b']['leaky_integrator_rate_4w_acc']}) ---")
            print(f"{'Candidate':15s} | {'s4_soma':7s} | {'s5_aisV':7s} | {'s6_cnt':7s} | {'s6_tim':7s} | {'s8_gA':7s} | {'s8_rxV':7s} | {'s8_rxS':7s} | {'AISspk':6s} | {'Silent':6s} | {'RxSpk':5s} | {'ms/tr':6s}")
            print("-" * 124)
            for m in MODELS:
                c = mres["candidates"][m]
                sb = c["task_b_stages"]
                st = c["task_b_stats_mean"]
                print(
                    f"{m:15s} | {sb['s4_soma_4w']['acc_mean']:7.3f} | {sb['s5_ais_v_4w']['acc_mean']:7.3f} | "
                    f"{sb['s6_ais_count_pop']['acc_mean']:7.3f} | {sb['s6_ais_timing_pop']['acc_mean']:7.3f} | "
                    f"{sb['s8_rx_gampa_4w']['acc_mean']:7.3f} | {sb['s8_rx_vsoma_4w']['acc_mean']:7.3f} | "
                    f"{sb['s8_rx_spikes']['acc_mean']:7.3f} | {st['mean_ais_spikes_per_trial']:6.2f} | "
                    f"{st['frac_silent_trials']:6.3f} | {st['mean_rx_spikes_per_trial']:5.2f} | {c['ms_per_trial']:6.3f}"
                )


if __name__ == "__main__":
    main()
