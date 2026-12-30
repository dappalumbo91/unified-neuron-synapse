"""Phase 5C.4 WP1 (Batched): Complete 8-stage dendrite-to-output information transmission audit on P3H_Dev_L1.

Fresh dev seeds: 821-825 (documented in V0_8_0_PHASE5C4_SEED_INVENTORY.md; 901-910 strictly locked).
Trains with BatchedPhase5TransferNetwork (cpu_float64) and runs a vectorized 8-stage probe
capturing all 8 stages simultaneously (input -> g_ampa -> dend peak/tpeak -> dend 2w/4w ->
soma peak/2w/4w -> AIS count/timing + sparsity -> downstream receiving neuron g_ampa/v_soma/spikes ->
online readout).
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.compartments.nonlinearities import dcaap_has_kinetics, dcaap_kinetic_step, dendritic_active_current
from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    NUM_CHANNELS,
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1

SEEDS = [821, 822, 823, 824, 825]
PAIR = "P3H_Dev_L1"
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C4_WP1_INFOPATH.json")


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


def batched_8stage_extract(
    bnet: BatchedPhase5TransferNetwork,
    trial_lists: List[List[Any]],  # [B][N]
) -> Tuple[List[Dict[str, np.ndarray]], List[np.ndarray], List[Dict[str, float]]]:
    """Vectorized 8-stage trace extraction over all M = B * N trials at once."""
    B = bnet.B
    N = len(trial_lists[0])
    M = B * N
    td, dev = bnet.dtype, bnet.device
    K = bnet.K
    num_out = bnet.num_out
    E = bnet.E
    dt = DT_MS
    T = trial_lists[0][0].spikes.shape[0]
    half = T // 2
    q = T // 4

    flat_trials = [trial_lists[b][n] for b in range(B) for n in range(N)]
    m_to_b = [b for b in range(B) for _ in range(N)]

    # Build effective synaptic weights [M, E]
    c_vecs = np.tile(np.array([0.5, 0.5]), (M, 1))
    if bnet.ctx_routing_logits is not None or bnet.w_ctx is not None:
        for mi, ex in enumerate(flat_trials):
            c_vecs[mi], _ = bnet._infer_context_i(m_to_b[mi], ex.spikes, None)

    if bnet.w_slow is not None:
        wb_np = bnet.w_slow[m_to_b].copy()
        if bnet.w_fast is not None:
            wb_np = wb_np + bnet.w_fast[m_to_b]
        if bnet.w_ctx is not None:
            wb_np = wb_np + np.einsum("mc,mce->me", c_vecs, bnet.w_ctx[m_to_b])
        w_min = float(bnet.plast_cfg.w_min) if bnet.plast_cfg is not None else 0.0
        w_max = float(bnet.plast_cfg.w_max) if bnet.plast_cfg is not None else 2.0
        wb_np = np.clip(wb_np, w_min, w_max)
    else:
        wb_np = bnet.w.detach().cpu().numpy()[m_to_b].copy()

    if bnet.routing_logits is not None:
        z_raw = bnet.routing_logits[m_to_b].copy()
        if bnet.ctx_routing_logits is not None:
            z_raw = z_raw + np.einsum("mc,mckd->mkd", c_vecs, bnet.ctx_routing_logits[m_to_b])
        z = z_raw / max(1e-6, bnet.cfg.routing_temp)
        z = z - np.max(z, axis=-1, keepdims=True)
        e_z = np.exp(z)
        rp = e_z / np.sum(e_z, axis=-1, keepdims=True)  # [M, NUM_CHANNELS, K]
        wb_np = wb_np * (float(K) * rp[:, bnet._edge_pre_ch_np, bnet._edge_dend_idx_np])

    w_eff = torch.tensor(wb_np, dtype=td, device=dev)  # [M, E]

    # Pre-pack input spikes [T, M, NUM_CHANNELS]
    sp_in = np.stack([ex.spikes.astype(np.float64) for ex in flat_trials], axis=1)  # [T, M, 4]
    sp_in_perm = np.zeros_like(sp_in)
    for mi in range(M):
        perm = bnet.channel_perms[m_to_b[mi]]
        for ch in range(NUM_CHANNELS):
            sp_in_perm[:, mi, perm[ch]] = sp_in[:, mi, ch]
    sp_t = torch.tensor(sp_in_perm, dtype=td, device=dev)

    # Initialize batched simulation state (exact parity with _eval_chunk)
    v_in = torch.full((M, NUM_CHANNELS), bnet.in_cfg.e_leak_mV, dtype=td, device=dev)
    ref_in = torch.zeros((M, NUM_CHANNELS), dtype=td, device=dev)
    v_out = torch.full((M, num_out, bnet.n_comp_out), bnet.out_cfg.e_leak_mV, dtype=td, device=dev)
    w_a_out = torch.zeros((M, num_out), dtype=td, device=dev)
    ref_out = torch.zeros((M, num_out), dtype=td, device=dev)
    soma_ap_g = torch.zeros((M, num_out), dtype=td, device=dev)
    dcaap_m_e = torch.zeros((M * num_out, K), dtype=td, device=dev)
    dcaap_h_e = torch.ones((M * num_out, K), dtype=td, device=dev)
    dcaap_r_e = torch.zeros((M * num_out, K), dtype=td, device=dev)
    dcaap_ref_e = torch.zeros((M * num_out, K), dtype=td, device=dev)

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

    # Downstream receiving neuron (batched M instances!)
    rx_cfg = NeuronConfig(num_dendrites=2, c_dend_pF=17.5, g_leak_dend_nS=1.0, g_axial_dend_soma_nS=6.0, e_leak_mV=-71.0, dendritic_mode="linear")
    rx_neuron = UnifiedNeuronV1(rx_cfg, SolverConfig(dt_ms=dt), batch_size=M)
    rx_neuron.reset_state()
    rx_s = torch.zeros((M, 2), dtype=td, device=dev)
    exp_d_rx = math.exp(-dt / 5.0)
    rx_ga = torch.zeros((M, 4), dtype=td, device=dev)
    rx_gn = torch.zeros_like(rx_ga)
    rx_gg = torch.zeros_like(rx_ga)

    # Accumulators [T, M, ...]
    g_dend_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    v_dend_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    v_soma_tr = np.zeros((T, M, num_out), dtype=np.float64)
    ais_spk_tr = np.zeros((T, M, num_out), dtype=np.float64)
    rx_g_tr = np.zeros((T, M, 2), dtype=np.float64)
    rx_vs_tr = np.zeros((T, M), dtype=np.float64)
    rx_spk_cnt = np.zeros((M,), dtype=np.float64)

    exp_d_syn = math.exp(-dt / bnet.syn_cfg.tau_decay_ms)
    has_rise = bnet.syn_cfg.tau_rise_ms > 0.0
    exp_r_syn = math.exp(-dt / bnet.syn_cfg.tau_rise_ms) if has_rise else 0.0
    biexp_norm = bnet._biexp_norm
    g_bar = bnet.syn_cfg.g_bar_nS
    has_soma_ap = bnet.out_cfg.soma_ap_pulse_g_nS > 0.0
    exp_soma_ap = math.exp(-dt / max(1e-6, bnet.out_cfg.soma_ap_pulse_tau_ms)) if has_soma_ap else 0.0
    near_thresh_v = bnet.out_cfg.v_thresh_ais_mV - 10.0
    n_sub_adex = max(1, int(bnet.solver_cfg.adex_substeps))
    in_c = bnet.in_cfg.c_soma_pF
    in_gl = bnet.in_cfg.g_leak_soma_nS
    in_el = bnet.in_cfg.e_leak_mV
    in_vth = bnet.in_cfg.v_thresh_ais_mV
    in_vr = bnet.in_cfg.v_reset_ais_mV
    in_tref = bnet.in_cfg.t_ref_ms
    in_pulse = bnet.input_current_pA
    delay_ms = bnet.syn_cfg.delay_ms
    tau_f = bnet.syn_cfg.tau_f_ms
    tau_d = bnet.syn_cfg.tau_d_ms
    u_base = bnet.syn_cfg.u_baseline
    m_idx = torch.arange(M, device=dev).unsqueeze(1).expand(M, E)
    e_idx = torch.arange(E, device=dev).unsqueeze(0).expand(M, E)

    for t_i in range(T):
        t_cur = t_i * dt
        t_next = t_cur + dt
        s_decay = s_decay * exp_d_syn
        sw_decay = sw_decay * exp_d_syn
        if has_rise:
            s_rise = s_rise * exp_r_syn
            sw_rise = sw_rise * exp_r_syn

        due = q_valid & (q_t_arr <= t_next + 1e-12)
        rem = torch.clamp(t_next - q_t_arr, min=0.0)
        fd = torch.exp(-rem / bnet.syn_cfg.tau_decay_ms)
        s_decay = s_decay + torch.where(due, q_rel * fd, 0.0).sum(dim=-1)
        sw_decay = sw_decay + torch.where(due, q_rel * q_wcap * fd, 0.0).sum(dim=-1)
        if has_rise:
            fr = torch.exp(-rem / bnet.syn_cfg.tau_rise_ms)
            s_rise = s_rise + torch.where(due, q_rel * fr, 0.0).sum(dim=-1)
            sw_rise = sw_rise + torch.where(due, q_rel * q_wcap * fr, 0.0).sum(dim=-1)
        q_valid = q_valid & (~due)

        sw_eff = biexp_norm * (sw_decay - sw_rise) if has_rise else sw_decay
        g_edge = g_bar * sw_eff
        g_ampa_out = torch.matmul(g_edge, bnet._edge_to_out_comp).view(M * num_out, bnet.n_comp_out)
        g_dend_tr[t_i] = g_ampa_out.view(M, num_out, bnet.n_comp_out)[:, :, :K].detach().cpu().numpy()

        # Input LIF step
        is_ref_in = ref_in > 0.0
        i_ext_in = sp_t[t_i] * in_pulse
        v_in_next = (in_c / dt * v_in + in_gl * in_el + i_ext_in) / (in_c / dt + in_gl)
        v_in = torch.where(is_ref_in, torch.full_like(v_in, in_vr), v_in_next)
        spk_in = (~is_ref_in) & (v_in >= in_vth)
        v_in = torch.where(spk_in, torch.full_like(v_in, in_vr), v_in)
        ref_in = torch.where(spk_in, torch.full_like(ref_in, in_tref), torch.clamp(ref_in - dt, min=0.0))

        # Enqueue pre spikes into synapse queues
        pre_spk_e = spk_in[:, bnet.edge_pre_ch]
        if pre_spk_e.any():
            dt_stp = torch.clamp(t_next - last_stp, min=0.0)
            u_dec = u_base + (u - u_base) * torch.exp(-dt_stp / max(1e-6, tau_f))
            x_dec = 1.0 - (1.0 - x) * torch.exp(-dt_stp / max(1e-6, tau_d))
            u_new = u_dec + u_base * (1.0 - u_dec)
            rel = u_new * x_dec
            x_new = x_dec - rel
            u = torch.where(pre_spk_e, u_new, u)
            x = torch.where(pre_spk_e, x_new, x)
            last_stp = torch.where(pre_spk_e, torch.full_like(last_stp, t_next), last_stp)
            slot = q_ptr
            q_t_arr[m_idx, e_idx, slot] = torch.where(pre_spk_e, torch.full_like(rel, t_next + delay_ms), q_t_arr[m_idx, e_idx, slot])
            q_rel[m_idx, e_idx, slot] = torch.where(pre_spk_e, rel, q_rel[m_idx, e_idx, slot])
            q_wcap[m_idx, e_idx, slot] = torch.where(pre_spk_e, w_eff, q_wcap[m_idx, e_idx, slot])
            q_valid[m_idx, e_idx, slot] = torch.where(pre_spk_e, torch.ones_like(pre_spk_e), q_valid[m_idx, e_idx, slot])
            q_ptr = torch.where(pre_spk_e, (q_ptr + 1) % Q, q_ptr)

        # Output neuron step
        v_flat = v_out.view(M * num_out, bnet.n_comp_out)
        w_a_flat = w_a_out.view(M * num_out)
        ref_flat = ref_out.view(M * num_out)
        sap_flat = soma_ap_g.view(M * num_out)
        if has_soma_ap:
            sap_flat = sap_flat * exp_soma_ap
        if bnet.out_cfg.dendritic_mode != "linear":
            i_act = torch.zeros_like(v_flat)
            if dcaap_has_kinetics(bnet.out_cfg):
                ia, dcaap_m_e, dcaap_h_e, dcaap_r_e, dcaap_ref_e = dcaap_kinetic_step(
                    v_flat[:, :K], dcaap_m_e, dcaap_h_e, dcaap_r_e, dcaap_ref_e, bnet.out_cfg, dt
                )
                i_act[:, :K] = ia
            else:
                i_act[:, :K] = dendritic_active_current(v_flat[:, :K], bnet.out_cfg)
            rhs_const = bnet.g_L_E_L_out.unsqueeze(0) - i_act
        else:
            rhs_const = bnet.g_L_E_L_out.unsqueeze(0)
        g_syn_e_base = g_ampa_out * bnet.out_cfg.e_ampa_mV
        near_thresh = v_flat[:, bnet.ais_idx] > near_thresh_v
        v1, w1, r1, sap1, spk1, _ = bnet._adex_substep_loop(v_flat, w_a_flat, ref_flat, sap_flat, g_ampa_out, g_syn_e_base, rhs_const, dt, 1, t_cur, has_soma_ap)
        v4, w4, r4, sap4, spk4, _ = bnet._adex_substep_loop(v_flat, w_a_flat, ref_flat, sap_flat, g_ampa_out, g_syn_e_base, rhs_const, dt, n_sub_adex, t_cur, has_soma_ap)
        nt_2d = near_thresh.unsqueeze(-1)
        v_out = torch.where(nt_2d, v4, v1).view(M, num_out, bnet.n_comp_out)
        w_a_out = torch.where(near_thresh, w4, w1).view(M, num_out)
        ref_out = torch.where(near_thresh, r4, r1).view(M, num_out)
        soma_ap_g = torch.where(near_thresh, sap4, sap1).view(M, num_out)
        spk_out = torch.where(near_thresh, spk4, spk1).view(M, num_out)

        v_dend_tr[t_i] = v_out[:, :, :K].detach().cpu().numpy()
        v_soma_tr[t_i] = v_out[:, :, bnet.soma_idx].detach().cpu().numpy()
        spk_np = spk_out.to(td).detach().cpu().numpy()
        ais_spk_tr[t_i] = spk_np

        # Downstream receiving neuron step (biophysical AMPA conductance driven by actual AIS spikes)
        rx_s = rx_s * exp_d_rx + spk_out.to(td)
        rx_g = 15.0 * rx_s
        rx_g_tr[t_i] = rx_g.detach().cpu().numpy()
        rx_ga[:, 0] = rx_g[:, 0]
        rx_ga[:, 1] = rx_g[:, 1]
        rx_out = rx_neuron.step(g_ampa_nS=rx_ga, g_nmda_nS=rx_gn, g_gaba_a_nS=rx_gg)
        rx_vs_tr[t_i] = rx_neuron.v[:, 2].detach().cpu().numpy()
        rx_spk_cnt += rx_out.spikes.to(td).detach().cpu().numpy()

    # Official online readout accuracy from bnet.evaluate_trials_batch
    eval_res = bnet.evaluate_trials_batch(trial_lists)

    # Slice per seed b in [0..B-1]
    feats_per_b: List[Dict[str, np.ndarray]] = []
    labels_per_b: List[np.ndarray] = []
    stats_per_b: List[Dict[str, float]] = []
    for b in range(B):
        sl = slice(b * N, (b + 1) * N)
        sp_b = sp_in[:, sl, :]  # [T, N, 4]
        gd_b = g_dend_tr[:, sl, :, :]  # [T, N, 2, K]
        vd_b = v_dend_tr[:, sl, :, :]
        vs_b = v_soma_tr[:, sl, :]
        as_b = ais_spk_tr[:, sl, :]
        rg_b = rx_g_tr[:, sl, :]
        rv_b = rx_vs_tr[:, sl]
        rs_b = rx_spk_cnt[sl]

        cnt = as_b.sum(axis=0)  # [N, 2]
        lat = np.full((N, num_out), float(T * dt), dtype=np.float64)
        for ni in range(N):
            for ui in range(num_out):
                idx_s = np.where(as_b[:, ni, ui] > 0.5)[0]
                if len(idx_s) > 0:
                    lat[ni, ui] = float(idx_s[0] * dt)

        fd = {
            "s1_input_2w": np.hstack([sp_b[:half].sum(0), sp_b[half:].sum(0)]),
            "s1_input_4w": np.hstack([sp_b[i * q : (i + 1) * q].sum(0) for i in range(4)]),
            "s2_gampa_2w": np.hstack([gd_b[:half].mean(0).reshape(N, -1), gd_b[half:].mean(0).reshape(N, -1)]),
            "s2_gampa_4w": np.hstack([gd_b[i * q : (i + 1) * q].mean(0).reshape(N, -1) for i in range(4)]),
            "s3_dend_peak": vd_b.max(axis=0).reshape(N, -1),
            "s3_dend_tpeak": (np.argmax(vd_b, axis=0) * dt).reshape(N, -1),
            "s4_dend_2w": np.hstack([vd_b[:half].mean(0).reshape(N, -1), vd_b[half:].mean(0).reshape(N, -1)]),
            "s4_dend_4w": np.hstack([vd_b[i * q : (i + 1) * q].mean(0).reshape(N, -1) for i in range(4)]),
            "s5_soma_peak": vs_b.max(axis=0),
            "s5_soma_2w": np.hstack([vs_b[:half].mean(0), vs_b[half:].mean(0)]),
            "s5_soma_4w": np.hstack([vs_b[i * q : (i + 1) * q].mean(0) for i in range(4)]),
            "s6_ais_count": cnt,
            "s6_ais_timing": np.hstack([lat, as_b[:half].sum(0), as_b[half:].sum(0)]),
            "s7_rx_gampa_2w": np.hstack([rg_b[:half].mean(0), rg_b[half:].mean(0)]),
            "s7_rx_vsoma_2w": np.column_stack([rv_b[:half].mean(0), rv_b[half:].mean(0), rv_b.max(0)]),
            "s7_rx_spikes": rs_b.reshape(N, 1),
        }
        feats_per_b.append(fd)
        labels_per_b.append(np.array([int(ex.label) for ex in trial_lists[b]], dtype=np.int64))
        stats_per_b.append({
            "online_readout_acc": float(eval_res[b]["acc"]),
            "mean_ais_spikes_per_trial": float(cnt.sum(axis=1).mean()),
            "frac_silent_trials": float(np.mean(cnt.sum(axis=1) == 0)),
            "frac_diff_firing_trials": float(np.mean(cnt[:, 0] != cnt[:, 1])),
            "mean_rx_spikes_per_trial": float(rs_b.mean()),
        })
    return feats_per_b, labels_per_b, stats_per_b


def eval_wp1_model(args: Tuple[str, Phase5Config]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    label, cfg = args
    t0 = time.time()
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset(PAIR, sb) for sb in bundles]
    init_seeds = [sb.model_init_seed for sb in bundles]

    bnet = BatchedPhase5TransferNetwork(cfg, init_seeds)
    # Train A (60 trials, batched B=5)
    for i in range(len(datasets[0]["train_a"])):
        bnet.run_trial_batch([ds["train_a"][i] for ds in datasets], learn=True)
    fa_tr, ya_tr, _ = batched_8stage_extract(bnet, [ds["train_a"] for ds in datasets])
    fa_te, ya_te, st_a = batched_8stage_extract(bnet, [ds["test_a"] for ds in datasets])

    # Consolidate & Train B (60 trials, batched B=5)
    bnet.consolidate_routing()
    bnet.consolidate_weights()
    for i in range(len(datasets[0]["train_b"])):
        bnet.run_trial_batch([ds["train_b"][i] for ds in datasets], learn=True)
    fb_tr, yb_tr, _ = batched_8stage_extract(bnet, [ds["train_b"] for ds in datasets])
    fb_te, yb_te, st_b = batched_8stage_extract(bnet, [ds["test_b"] for ds in datasets])

    def summarize(ftr, ytr, fte, yte):
        out = {}
        for k in ftr[0]:
            accs, mis = [], []
            for bi in range(len(SEEDS)):
                a, m = ridge_eval(ftr[bi][k], ytr[bi], fte[bi][k], yte[bi])
                accs.append(a); mis.append(m)
            out[k] = {"acc": round(float(np.mean(accs)), 4), "mi_bits": round(float(np.mean(mis)), 4)}
        return out

    def agg_st(lst):
        return {k: round(float(np.mean([d[k] for d in lst])), 4) for k in lst[0]}

    return {
        "label": label,
        "routing_mode": cfg.routing_mode,
        "dendritic_mode": cfg.dendritic_mode,
        "dcaap_use_m_kinetics": cfg.dcaap_use_m_kinetics,
        "task_a_stages": summarize(fa_tr, ya_tr, fa_te, ya_te),
        "task_b_stages": summarize(fb_tr, yb_tr, fb_te, yb_te),
        "task_a_stats": agg_st(st_a),
        "task_b_stats": agg_st(st_b),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    cfgs = build_phase5c2_configs("cpu_float64")
    a_fix = cfgs["A_U4_Ref"]
    g_lrn = cfgs["G_U6_DCaAP_STCConsolidated"]

    targets = [
        ("linear_fix", dataclasses.replace(a_fix, name="wp1_lin_fix", dendritic_mode="linear")),
        ("static_dcaap_fix", dataclasses.replace(a_fix, name="wp1_stat_fix", dendritic_mode="gidon_dcaap")),
        ("dcaap_m_fix", dataclasses.replace(a_fix, name="wp1_m_fix", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)),
        ("static_dcaap_lrn", dataclasses.replace(g_lrn, name="wp1_stat_lrn", dendritic_mode="gidon_dcaap")),
        ("dcaap_m_lrn", dataclasses.replace(g_lrn, name="wp1_m_lrn", dendritic_mode="gidon_dcaap", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0)),
    ]

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(eval_wp1_model, targets))

    by_name = {r["label"]: r for r in rows}
    assert by_name["dcaap_m_fix"]["task_b_stats"]["online_readout_acc"] != by_name["dcaap_m_lrn"]["task_b_stats"]["online_readout_acc"], "fix vs lrn identical!"

    OUT_PATH.write_text(json.dumps({"pair": PAIR, "seeds": SEEDS, "results": by_name, "elapsed_s": round(time.time() - t0, 2)}, indent=2) + "\n", encoding="utf-8")

    print(f"=== WP1 8-Stage Information Transmission on P3H_Dev_L1 (seeds 821-825, {time.time()-t0:.1f}s) ===")
    stages = ["s1_input_2w", "s2_gampa_2w", "s3_dend_peak", "s3_dend_tpeak", "s4_dend_2w", "s4_dend_4w", "s5_soma_peak", "s5_soma_2w", "s5_soma_4w", "s6_ais_count", "s6_ais_timing", "s7_rx_gampa_2w", "s7_rx_vsoma_2w", "s7_rx_spikes"]
    hdr = f"{'Stage (Task B)':16s} | " + " | ".join(f"{r['label']:16s}" for r in rows)
    print(hdr)
    print("-" * len(hdr))
    for st in stages:
        vals = " | ".join(f"{r['task_b_stages'][st]['acc']:6.3f} (MI={r['task_b_stages'][st]['mi_bits']:.2f})" for r in rows)
        print(f"{st:16s} | {vals}")
    print("-" * len(hdr))
    print("Online readout B | " + " | ".join(f"{r['task_b_stats']['online_readout_acc']:16.3f}" for r in rows))
    print("AIS spk/trial  B | " + " | ".join(f"{r['task_b_stats']['mean_ais_spikes_per_trial']:16.2f}" for r in rows))
    print("Silent frac    B | " + " | ".join(f"{r['task_b_stats']['frac_silent_trials']:16.3f}" for r in rows))
    print("Diff-fire frac B | " + " | ".join(f"{r['task_b_stats']['frac_diff_firing_trials']:16.3f}" for r in rows))
    print("Rx spk/trial   B | " + " | ".join(f"{r['task_b_stats']['mean_rx_spikes_per_trial']:16.2f}" for r in rows))


if __name__ == "__main__":
    main()

