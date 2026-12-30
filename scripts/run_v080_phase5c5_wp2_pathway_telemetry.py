"""Phase 5C.5 WP2 & WP3: Full 8-Stage Instrumented Neural Transmission & Passive Telemetry.

Diagnostic workloads (development only, dev seeds 821-825; confirmation seeds 901-910 locked):
  1. P3H_Dev_L1 (hard temporal-order discrimination)
  2. P3_TemporalSequence_OrderTransfer (original P3 temporal-order task)

Measurement only: zero mechanism changes, zero threshold adjustments, zero forced firing.
Records all 8 pathway stages with identical ridge linear decoding + MI bits at comparable stages,
explicitly separating voltage information, spike-count information, spike-timing information
(single-neuron vs population), and downstream DynamicSynapse + receiving-neuron transmission.
Attaches CognitiveTelemetryObserver passively and verifies exact 0.0 perturbation parity.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import gzip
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
from unified_neuron_synapse.compartments.nonlinearities import (
    dcaap_has_kinetics,
    dcaap_kinetic_step,
    dendritic_active_current,
)
from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.network.eval_isolation import capture_network_snapshot
from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    NUM_CHANNELS,
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from unified_neuron_synapse.telemetry import CognitiveTelemetryObserver

SEEDS = [821, 822, 823, 824, 825]
PAIRS = ["P3H_Dev_L1", "P3_TemporalSequence_OrderTransfer"]
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C5_WP2_WP3_PATHWAY_TELEMETRY.json")
TRACE_GZ_PATH = Path("docs/validation/V0_8_0_PHASE5C5_WP2_SAMPLE_TRACES.json.gz")


def ridge_eval(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, lam: float = 1.0
) -> Tuple[float, float]:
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


def batched_full_8stage_instrument(
    bnet: BatchedPhase5TransferNetwork,
    trial_lists: List[List[Any]],
    record_telemetry: bool = False,
    online_preds: List[List[int]] | None = None,
) -> Dict[str, Any]:
    """Vectorized passive 8-stage pathway instrumentation over all M = B * N trials."""
    t_wall0 = time.perf_counter()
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

    # Effective synaptic weights (read-only snapshot; does NOT mutate bnet)
    c_vecs = np.tile(np.array([0.5, 0.5]), (M, 1))
    if bnet.ctx_routing_logits is not None or bnet.w_ctx is not None:
        _saved_ctx = bnet.context_state.copy()
        for mi, ex in enumerate(flat_trials):
            c_vecs[mi], _ = bnet._infer_context_member(m_to_b[mi], ex.spikes, None)
        bnet.context_state[:] = _saved_ctx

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
        rp = e_z / np.sum(e_z, axis=-1, keepdims=True)
        wb_np = wb_np * (float(K) * rp[:, bnet._edge_pre_ch_np, bnet._edge_dend_idx_np])

    w_eff = torch.tensor(wb_np, dtype=td, device=dev)

    sp_in = np.stack([ex.spikes.astype(np.float64) for ex in flat_trials], axis=1)  # [T, M, 4]
    sp_in_perm = np.zeros_like(sp_in)
    for mi in range(M):
        perm = bnet.channel_perms[m_to_b[mi]]
        for ch in range(NUM_CHANNELS):
            sp_in_perm[:, mi, perm[ch]] = sp_in[:, mi, ch]
    sp_t = torch.tensor(sp_in_perm, dtype=td, device=dev)

    # Simulation state (isolated clone)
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

    # Stage 8: Downstream DynamicSynapse (matching syn_cfg STP + bi-exp AMPA) -> receiving UnifiedNeuronV1
    rx_cfg = NeuronConfig(
        num_dendrites=2,
        c_dend_pF=bnet.out_cfg.c_dend_pF,
        g_leak_dend_nS=bnet.out_cfg.g_leak_dend_nS,
        g_axial_dend_soma_nS=bnet.out_cfg.g_axial_dend_soma_nS,
        g_axial_soma_ais_nS=bnet.out_cfg.g_axial_soma_ais_nS,
        e_leak_mV=bnet.out_cfg.e_leak_mV,
        dendritic_mode="linear",
    )
    rx_neuron = UnifiedNeuronV1(rx_cfg, SolverConfig(dt_ms=dt), batch_size=M)
    rx_neuron.reset_state()
    rx_u = torch.full((M, num_out), bnet.syn_cfg.u_baseline, dtype=td, device=dev)
    rx_x = torch.ones((M, num_out), dtype=td, device=dev)
    rx_last_t = torch.zeros((M, num_out), dtype=td, device=dev)
    rx_s_decay = torch.zeros((M, num_out), dtype=td, device=dev)
    rx_s_rise = torch.zeros((M, num_out), dtype=td, device=dev)
    rx_ga = torch.zeros((M, 4), dtype=td, device=dev)
    rx_gn = torch.zeros_like(rx_ga)
    rx_gg = torch.zeros_like(rx_ga)

    # Full 8-stage accumulators [T, M, ...]
    g_dend_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    v_dend_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    i_syn_dend_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    i_dcaap_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    i_ax_ds_tr = np.zeros((T, M, num_out, K), dtype=np.float64)
    v_soma_tr = np.zeros((T, M, num_out), dtype=np.float64)
    i_ax_sa_tr = np.zeros((T, M, num_out), dtype=np.float64)
    v_ais_tr = np.zeros((T, M, num_out), dtype=np.float64)
    w_a_tr = np.zeros((T, M, num_out), dtype=np.float64)
    i_exp_ais_tr = np.zeros((T, M, num_out), dtype=np.float64)
    ais_spk_tr = np.zeros((T, M, num_out), dtype=np.float64)
    rx_rel_tr = np.zeros((T, M, num_out), dtype=np.float64)
    rx_g_tr = np.zeros((T, M, num_out), dtype=np.float64)
    rx_vd_tr = np.zeros((T, M, 2), dtype=np.float64)
    rx_vs_tr = np.zeros((T, M), dtype=np.float64)
    rx_vais_tr = np.zeros((T, M), dtype=np.float64)
    rx_spk_cnt = np.zeros((M,), dtype=np.float64)

    exp_d_syn = math.exp(-dt / bnet.syn_cfg.tau_decay_ms)
    has_rise = bnet.syn_cfg.tau_rise_ms > 0.0
    exp_r_syn = math.exp(-dt / bnet.syn_cfg.tau_rise_ms) if has_rise else 0.0
    biexp_norm = bnet._biexp_norm
    g_bar = bnet.syn_cfg.g_bar_nS
    has_soma_ap = bnet.out_cfg.soma_ap_pulse_g_nS > 0.0
    exp_soma_ap = math.exp(-dt / max(1e-6, bnet.out_cfg.soma_ap_pulse_tau_ms)) if has_soma_ap else 0.0
    v_th_ais = float(bnet.out_cfg.v_thresh_ais_mV)
    delta_t_ais = float(bnet.out_cfg.delta_t_ais_mV)
    g_l_ais = float(bnet.out_cfg.g_leak_ais_nS)
    g_ax_ds = float(bnet.out_cfg.g_axial_dend_soma_nS)
    g_ax_sa = float(bnet.out_cfg.g_axial_soma_ais_nS)
    e_ampa = float(bnet.out_cfg.e_ampa_mV)
    near_thresh_v = v_th_ais - 10.0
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
        g_d_np = g_ampa_out.view(M, num_out, bnet.n_comp_out)[:, :, :K].detach().cpu().numpy()
        g_dend_tr[t_i] = g_d_np

        # Stage 1->2: Input LIF
        is_ref_in = ref_in > 0.0
        i_ext_in = sp_t[t_i] * in_pulse
        v_in_next = (in_c / dt * v_in + in_gl * in_el + i_ext_in) / (in_c / dt + in_gl)
        v_in = torch.where(is_ref_in, torch.full_like(v_in, in_vr), v_in_next)
        spk_in = (~is_ref_in) & (v_in >= in_vth)
        v_in = torch.where(spk_in, torch.full_like(v_in, in_vr), v_in)
        ref_in = torch.where(spk_in, torch.full_like(ref_in, in_tref), torch.clamp(ref_in - dt, min=0.0))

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
            q_t_arr[m_idx, e_idx, slot] = torch.where(
                pre_spk_e, torch.full_like(rel, t_next + delay_ms), q_t_arr[m_idx, e_idx, slot]
            )
            q_rel[m_idx, e_idx, slot] = torch.where(pre_spk_e, rel, q_rel[m_idx, e_idx, slot])
            q_wcap[m_idx, e_idx, slot] = torch.where(pre_spk_e, w_eff, q_wcap[m_idx, e_idx, slot])
            q_valid[m_idx, e_idx, slot] = torch.where(pre_spk_e, torch.ones_like(pre_spk_e), q_valid[m_idx, e_idx, slot])
            q_ptr = torch.where(pre_spk_e, (q_ptr + 1) % Q, q_ptr)

        # Stage 3-6: Output neuron step
        v_flat = v_out.view(M * num_out, bnet.n_comp_out)
        w_a_flat = w_a_out.view(M * num_out)
        ref_flat = ref_out.view(M * num_out)
        sap_flat = soma_ap_g.view(M * num_out)
        if has_soma_ap:
            sap_flat = sap_flat * exp_soma_ap

        i_dcaap_step = np.zeros((M, num_out, K), dtype=np.float64)
        if bnet.out_cfg.dendritic_mode != "linear":
            i_act = torch.zeros_like(v_flat)
            if dcaap_has_kinetics(bnet.out_cfg):
                ia, dcaap_m_e, dcaap_h_e, dcaap_r_e, dcaap_ref_e = dcaap_kinetic_step(
                    v_flat[:, :K], dcaap_m_e, dcaap_h_e, dcaap_r_e, dcaap_ref_e, bnet.out_cfg, dt
                )
                i_act[:, :K] = ia
            else:
                i_act[:, :K] = dendritic_active_current(v_flat[:, :K], bnet.out_cfg)
            i_dcaap_step = (-i_act[:, :K]).view(M, num_out, K).detach().cpu().numpy()
            rhs_const = bnet.g_L_E_L_out.unsqueeze(0) - i_act
        else:
            rhs_const = bnet.g_L_E_L_out.unsqueeze(0)

        g_syn_e_base = g_ampa_out * bnet.out_cfg.e_ampa_mV
        near_thresh = v_flat[:, bnet.ais_idx] > near_thresh_v
        v1, w1, r1, sap1, spk1, _ = bnet._adex_substep_loop(
            v_flat, w_a_flat, ref_flat, sap_flat, g_ampa_out, g_syn_e_base, rhs_const, dt, 1, t_cur, has_soma_ap
        )
        v4, w4, r4, sap4, spk4, _ = bnet._adex_substep_loop(
            v_flat, w_a_flat, ref_flat, sap_flat, g_ampa_out, g_syn_e_base, rhs_const, dt, n_sub_adex, t_cur, has_soma_ap
        )
        nt_2d = near_thresh.unsqueeze(-1)
        v_out = torch.where(nt_2d, v4, v1).view(M, num_out, bnet.n_comp_out)
        w_a_out = torch.where(near_thresh, w4, w1).view(M, num_out)
        ref_out = torch.where(near_thresh, r4, r1).view(M, num_out)
        soma_ap_g = torch.where(near_thresh, sap4, sap1).view(M, num_out)
        spk_out = torch.where(near_thresh, spk4, spk1).view(M, num_out)

        vd_np = v_out[:, :, :K].detach().cpu().numpy()
        vs_np = v_out[:, :, bnet.soma_idx].detach().cpu().numpy()
        vais_np = v_out[:, :, bnet.ais_idx].detach().cpu().numpy()
        wa_np = w_a_out.detach().cpu().numpy()
        spk_np = spk_out.to(td).detach().cpu().numpy()

        v_dend_tr[t_i] = vd_np
        i_syn_dend_tr[t_i] = g_d_np * (e_ampa - vd_np)
        i_dcaap_tr[t_i] = i_dcaap_step
        i_ax_ds_tr[t_i] = g_ax_ds * (vd_np - vs_np[:, :, None])
        v_soma_tr[t_i] = vs_np
        i_ax_sa_tr[t_i] = g_ax_sa * (vs_np - vais_np)
        v_ais_tr[t_i] = vais_np
        w_a_tr[t_i] = wa_np
        if delta_t_ais > 0.0:
            exp_arg = np.clip((vais_np - v_th_ais) / delta_t_ais, -30.0, 15.0)
            i_exp_ais_tr[t_i] = g_l_ais * delta_t_ais * np.exp(exp_arg)
        ais_spk_tr[t_i] = spk_np

        # Stage 8: Downstream DynamicSynapse STP + bi-exp conductance -> receiving neuron
        rx_s_decay = rx_s_decay * exp_d_syn
        if has_rise:
            rx_s_rise = rx_s_rise * exp_r_syn
        if spk_out.any():
            dt_rx = torch.clamp(t_next - rx_last_t, min=0.0)
            u_dec_r = u_base + (rx_u - u_base) * torch.exp(-dt_rx / max(1e-6, tau_f))
            x_dec_r = 1.0 - (1.0 - rx_x) * torch.exp(-dt_rx / max(1e-6, tau_d))
            u_new_r = u_dec_r + u_base * (1.0 - u_dec_r)
            rel_r = torch.where(spk_out, u_new_r * x_dec_r, torch.zeros_like(u_new_r))
            x_new_r = x_dec_r - rel_r
            rx_u = torch.where(spk_out, u_new_r, rx_u)
            rx_x = torch.where(spk_out, x_new_r, rx_x)
            rx_last_t = torch.where(spk_out, torch.full_like(rx_last_t, t_next), rx_last_t)
            rx_s_decay = rx_s_decay + rel_r
            if has_rise:
                rx_s_rise = rx_s_rise + rel_r
            rx_rel_tr[t_i] = rel_r.detach().cpu().numpy()

        rx_sw = biexp_norm * (rx_s_decay - rx_s_rise) if has_rise else rx_s_decay
        rx_g = g_bar * rx_sw  # [M, num_out]
        rx_g_tr[t_i] = rx_g.detach().cpu().numpy()
        rx_ga[:, :2] = rx_g[:, :2]
        rx_out = rx_neuron.step(g_ampa_nS=rx_ga, g_nmda_nS=rx_gn, g_gaba_a_nS=rx_gg)
        rx_v_np = rx_out.v_mV.detach().cpu().numpy()
        rx_vd_tr[t_i] = rx_v_np[:, :2]
        rx_vs_tr[t_i] = rx_v_np[:, 2]
        rx_vais_tr[t_i] = rx_v_np[:, 3]
        rx_spk_cnt += rx_out.spikes.to(td).detach().cpu().numpy()

    sim_elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
    ms_per_trial = sim_elapsed_ms / max(1, M)

    # Extract comparable stage features per seed (same ridge decoder across all stages)
    stage_feats_by_b: List[Dict[str, np.ndarray]] = []
    labels_by_b: List[np.ndarray] = []
    phys_stats_by_b: List[Dict[str, Any]] = []
    telemetry_summaries_by_b: List[Dict[str, Any]] = []
    sample_trace_b0: Dict[str, Any] | None = None

    e_leak = float(bnet.out_cfg.e_leak_mV)
    t_grid_ms = np.arange(T, dtype=np.float64) * dt

    for b in range(B):
        s0, s1 = b * N, (b + 1) * N
        y = np.array([int(trial_lists[b][n].label) for n in range(N)], dtype=np.int64)
        labels_by_b.append(y)

        # Stage 1: Input
        inp = sp_in[:, s0:s1, :]  # [T, N, 4]
        s1_2w = np.concatenate([inp[:half].sum(0), inp[half:].sum(0)], axis=1)
        s1_4w = np.concatenate([inp[i * q : (i + 1) * q].sum(0) for i in range(4)], axis=1)

        # Stage 2: Synaptic conductance
        gd = g_dend_tr[:, s0:s1, :, :]  # [T, N, num_out, K]
        s2_2w = np.concatenate([gd[:half].mean(0).reshape(N, -1), gd[half:].mean(0).reshape(N, -1)], axis=1)
        s2_4w = np.concatenate([gd[i * q : (i + 1) * q].mean(0).reshape(N, -1) for i in range(4)], axis=1)

        # Stage 3: Dendritic voltage & currents
        vd = v_dend_tr[:, s0:s1, :, :]
        id_syn = i_syn_dend_tr[:, s0:s1, :, :]
        id_ca = i_dcaap_tr[:, s0:s1, :, :]
        id_ax = i_ax_ds_tr[:, s0:s1, :, :]
        s3_dend_peak = vd.max(0).reshape(N, -1)
        s3_dend_tpeak = (vd.argmax(0).astype(np.float64) * dt).reshape(N, -1)
        s3_dend_2w = np.concatenate([vd[:half].mean(0).reshape(N, -1), vd[half:].mean(0).reshape(N, -1)], axis=1)
        s3_dend_4w = np.concatenate([vd[i * q : (i + 1) * q].mean(0).reshape(N, -1) for i in range(4)], axis=1)

        # Stage 4: Soma voltage & incoming axial current
        vs = v_soma_tr[:, s0:s1, :]
        ia_sa = i_ax_sa_tr[:, s0:s1, :]
        s4_soma_peak = vs.max(0)
        s4_soma_2w = np.concatenate([vs[:half].mean(0), vs[half:].mean(0)], axis=1)
        s4_soma_4w = np.concatenate([vs[i * q : (i + 1) * q].mean(0) for i in range(4)], axis=1)

        # Stage 5: AIS voltage (internal analog, kept separate from spikes!)
        vais = v_ais_tr[:, s0:s1, :]
        wa = w_a_tr[:, s0:s1, :]
        iexp = i_exp_ais_tr[:, s0:s1, :]
        s5_ais_v_4w = np.concatenate([vais[i * q : (i + 1) * q].mean(0) for i in range(4)], axis=1)

        # Stage 6 & 7: Spike initiation & Output event stream (single-neuron vs population!)
        sp = ais_spk_tr[:, s0:s1, :]  # [T, N, num_out]
        sp_cnt = sp.sum(0)  # [N, num_out]
        s6_count_pop = sp_cnt
        s6_count_n0 = sp_cnt[:, 0:1]
        s6_count_n1 = sp_cnt[:, 1:2] if num_out > 1 else sp_cnt[:, 0:1]

        # Spike timing (first spike latency + 4-window spike counts)
        first_lat = np.full((N, num_out), T * dt, dtype=np.float64)
        isi_list: List[float] = []
        burst_trials = 0
        for ni in range(N):
            trial_has_burst = False
            for oi in range(num_out):
                idx = np.flatnonzero(sp[:, ni, oi] > 0.5)
                if len(idx) > 0:
                    first_lat[ni, oi] = float(idx[0] * dt)
                if len(idx) >= 2:
                    isis = np.diff(idx) * dt
                    isi_list.extend(isis.tolist())
                    if np.any(isis <= 10.0):
                        trial_has_burst = True
            if trial_has_burst:
                burst_trials += 1

        sp_4w = np.concatenate([sp[i * q : (i + 1) * q].sum(0) for i in range(4)], axis=1)  # [N, 4*num_out]
        s6_timing_pop = np.concatenate([sp_4w, first_lat], axis=1)
        s6_timing_n0 = np.concatenate([sp[i * q : (i + 1) * q, :, 0:1].sum(0) for i in range(4)] + [first_lat[:, 0:1]], axis=1)
        s6_timing_n1 = (
            np.concatenate([sp[i * q : (i + 1) * q, :, 1:2].sum(0) for i in range(4)] + [first_lat[:, 1:2]], axis=1)
            if num_out > 1
            else s6_timing_n0
        )

        # Stage 8: Downstream synaptic release, conductance, receiving neuron
        rrel = rx_rel_tr[:, s0:s1, :]
        rg = rx_g_tr[:, s0:s1, :]
        rvd = rx_vd_tr[:, s0:s1, :]
        rvs = rx_vs_tr[:, s0:s1]
        rspk = rx_spk_cnt[s0:s1]

        s8_rx_rel_4w = np.concatenate([rrel[i * q : (i + 1) * q].sum(0) for i in range(4)], axis=1)
        s8_rx_g_4w = np.concatenate([rg[i * q : (i + 1) * q].mean(0) for i in range(4)], axis=1)
        s8_rx_vd_4w = np.concatenate([rvd[i * q : (i + 1) * q].mean(0) for i in range(4)], axis=1)
        s8_rx_vs_4w = np.stack([rvs[i * q : (i + 1) * q].mean(0) for i in range(4)], axis=1)
        s8_rx_spikes = rspk[:, None]

        stage_feats_by_b.append(
            {
                "s1_input_2w": s1_2w,
                "s1_input_4w": s1_4w,
                "s2_gampa_2w": s2_2w,
                "s2_gampa_4w": s2_4w,
                "s3_dend_peak": s3_dend_peak,
                "s3_dend_tpeak": s3_dend_tpeak,
                "s3_dend_2w": s3_dend_2w,
                "s3_dend_4w": s3_dend_4w,
                "s4_soma_peak": s4_soma_peak,
                "s4_soma_2w": s4_soma_2w,
                "s4_soma_4w": s4_soma_4w,
                "s5_ais_v_4w": s5_ais_v_4w,
                "s6_ais_count_single_n0": s6_count_n0,
                "s6_ais_count_single_n1": s6_count_n1,
                "s6_ais_count_pop": s6_count_pop,
                "s6_ais_timing_single_n0": s6_timing_n0,
                "s6_ais_timing_single_n1": s6_timing_n1,
                "s6_ais_timing_pop": s6_timing_pop,
                "s8_rx_release_4w": s8_rx_rel_4w,
                "s8_rx_gampa_4w": s8_rx_g_4w,
                "s8_rx_vdend_4w": s8_rx_vd_4w,
                "s8_rx_vsoma_4w": s8_rx_vs_4w,
                "s8_rx_spikes": s8_rx_spikes,
            }
        )

        # Detailed biophysical diagnostics (threshold margins, attenuation, currents)
        total_spk_trial = sp_cnt.sum(axis=1)  # [N]
        silent_mask = total_spk_trial == 0
        firing_mask = ~silent_mask
        peak_vd = vd.max(axis=0)  # [N, num_out, K]
        peak_vs = vs.max(axis=0)  # [N, num_out]
        peak_vais = vais.max(axis=0)  # [N, num_out]
        dv_dend = np.maximum(0.0, peak_vd.mean(axis=-1) - e_leak)  # [N, num_out]
        dv_soma = np.maximum(0.0, peak_vs - e_leak)
        dv_ais = np.maximum(0.0, peak_vais - e_leak)
        margin_peak = peak_vais - v_th_ais  # [N, num_out]; negative = fell short of threshold!
        best_margin_trial = margin_peak.max(axis=1)  # [N]

        phys_stats_by_b.append(
            {
                "mean_g_ampa_peak_nS": float(gd.max(axis=0).mean()),
                "mean_i_syn_dend_peak_pA": float(id_syn.max(axis=0).mean()),
                "mean_i_dcaap_peak_pA": float(id_ca.max(axis=0).mean()),
                "mean_i_axial_dend_soma_peak_pA": float(id_ax.max(axis=0).mean()),
                "mean_i_axial_soma_ais_peak_pA": float(ia_sa.max(axis=0).mean()),
                "mean_v_dend_peak_mV": float(peak_vd.mean()),
                "mean_v_soma_peak_mV": float(peak_vs.mean()),
                "mean_v_ais_peak_mV": float(peak_vais.mean()),
                "v_thresh_ais_mV": v_th_ais,
                "e_leak_mV": e_leak,
                "attenuation_soma_over_dend": float(dv_soma.mean() / max(1e-9, dv_dend.mean())),
                "attenuation_ais_over_soma": float(dv_ais.mean() / max(1e-9, dv_soma.mean())),
                "ais_margin_all_trials_mV": float(best_margin_trial.mean()),
                "ais_margin_silent_trials_mV": float(best_margin_trial[silent_mask].mean()) if silent_mask.any() else None,
                "ais_margin_firing_trials_mV": float(best_margin_trial[firing_mask].mean()) if firing_mask.any() else None,
                "mean_w_a_peak_pA": float(wa.max(axis=0).mean()),
                "mean_i_exp_ais_peak_pA": float(iexp.max(axis=0).mean()),
                "mean_ais_spikes_per_trial": float(total_spk_trial.mean()),
                "frac_silent_trials": float(silent_mask.mean()),
                "frac_diff_firing_trials": float(np.mean(sp_cnt[:, 0] != sp_cnt[:, 1])) if num_out > 1 else 0.0,
                "frac_burst_trials": float(burst_trials / max(1, N)),
                "mean_isi_ms": float(np.mean(isi_list)) if isi_list else None,
                "mean_rx_release_sum": float(rrel.sum(axis=0).mean()),
                "mean_rx_g_peak_nS": float(rg.max(axis=0).mean()),
                "mean_rx_epsp_soma_mV": float((rvs.max(axis=0) - e_leak).mean()),
                "mean_rx_spikes_per_trial": float(rspk.mean()),
            }
        )

        # Passive WP3 Telemetry Observer
        if record_telemetry:
            obs = CognitiveTelemetryObserver(enabled=True, track_allocations=(b == 0))
            obs.start()
            preds_b = online_preds[b] if online_preds is not None else [int(y[ni]) for ni in range(N)]
            for ni in range(N):
                obs.observe_trial(
                    trial_idx=ni,
                    correct=(int(preds_b[ni]) == int(y[ni])),
                    label=int(y[ni]),
                    dt_ms=dt,
                    cycle_duration_ms=ms_per_trial,
                    v_dend=vd[:, ni, :, :],
                    v_soma=vs[:, ni, :],
                    v_ais=vais[:, ni, :],
                    i_syn_dend=id_syn[:, ni, :, :],
                    i_axial_dend_soma=id_ax[:, ni, :, :],
                    i_axial_soma_ais=ia_sa[:, ni, :],
                    ais_spikes=sp[:, ni, :],
                    ais_v_thresh_mV=v_th_ais,
                    downstream_g_nS=rg[:, ni, :],
                    downstream_spikes=int(round(rspk[ni])),
                )
            telemetry_summaries_by_b.append(obs.summarize())

        if b == 0 and sample_trace_b0 is None:
            # Store 2 compact representative trial traces (1 label=0, 1 label=1), downsampled every 2 steps (0.5 ms)
            step = 2
            idx0 = int(np.flatnonzero(y == 0)[0]) if np.any(y == 0) else 0
            idx1 = int(np.flatnonzero(y == 1)[0]) if np.any(y == 1) else min(1, N - 1)
            sample_trace_b0 = {}
            for tag, ni in [("label_0", idx0), ("label_1", idx1)]:
                sample_trace_b0[tag] = {
                    "t_ms": np.round(t_grid_ms[::step], 3).tolist(),
                    "v_dend_n0_mV": np.round(vd[::step, ni, 0, :], 3).tolist(),
                    "v_soma_n0_mV": np.round(vs[::step, ni, 0], 3).tolist(),
                    "v_ais_n0_mV": np.round(vais[::step, ni, 0], 3).tolist(),
                    "w_a_n0_pA": np.round(wa[::step, ni, 0], 3).tolist(),
                    "i_ax_sa_n0_pA": np.round(ia_sa[::step, ni, 0], 3).tolist(),
                    "ais_spikes_total": int(round(total_spk_trial[ni])),
                    "rx_v_soma_mV": np.round(rvs[::step, ni], 3).tolist(),
                }

    return {
        "stage_feats_by_b": stage_feats_by_b,
        "labels_by_b": labels_by_b,
        "phys_stats_by_b": phys_stats_by_b,
        "telemetry_by_b": telemetry_summaries_by_b,
        "sample_trace_b0": sample_trace_b0,
    }


def eval_config_pair(args: Tuple[str, str, Phase5Config]) -> Dict[str, Any]:
    pair, label, cfg = args
    torch.set_num_threads(1)
    bundles = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    dsets = [generate_pair_dataset(pair, sb) for sb in bundles]
    bnet = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed for sb in bundles])

    # Standard Phase 5 training (Task A -> consolidate -> Task B)
    for i in range(len(dsets[0]["train_a"])):
        bnet.run_trial_batch([ds["train_a"][i] for ds in dsets], learn=True)
    bnet.consolidate_routing(); bnet.consolidate_weights()
    for i in range(len(dsets[0]["train_b"])):
        bnet.run_trial_batch([ds["train_b"][i] for ds in dsets], learn=True)

    # Capture post-training snapshot BEFORE instrumentation to verify 0.0 perturbation parity
    snap_before = capture_network_snapshot(bnet)

    # Online readout evaluation on Task B test (uninstrumented)
    test_b_trials = [ds["test_b"] for ds in dsets]
    n_eval = len(test_b_trials[0])
    online_preds: List[List[int]] = [[] for _ in range(len(SEEDS))]
    for i in range(n_eval):
        outs = bnet.run_trial_batch([test_b_trials[b][i] for b in range(len(SEEDS))], learn=False)
        for b in range(len(SEEDS)):
            online_preds[b].append(int(outs[b]["pred"]))

    snap_after_eval = capture_network_snapshot(bnet)

    # Run passive 8-stage instrumentation on train_b (for ridge decoder fit) and test_b (for test + telemetry)
    probe_tr = batched_full_8stage_instrument(bnet, [ds["train_b"] for ds in dsets], record_telemetry=False)
    probe_te = batched_full_8stage_instrument(
        bnet, test_b_trials, record_telemetry=True, online_preds=online_preds
    )

    # Verify instrumentation did NOT mutate a single byte of bnet state!
    snap_after_inst = capture_network_snapshot(bnet)
    parity_ok = snap_after_eval.state_sha256 == snap_after_inst.state_sha256

    stage_names = list(probe_tr["stage_feats_by_b"][0].keys())
    stage_agg: Dict[str, Dict[str, float]] = {}
    per_seed: List[Dict[str, Any]] = []

    for b, seed in enumerate(SEEDS):
        y_tr = probe_tr["labels_by_b"][b]
        y_te = probe_te["labels_by_b"][b]
        online_acc = float(np.mean(np.array(online_preds[b]) == y_te))
        seed_stages: Dict[str, Dict[str, float]] = {}
        for st in stage_names:
            acc, mi = ridge_eval(
                probe_tr["stage_feats_by_b"][b][st], y_tr, probe_te["stage_feats_by_b"][b][st], y_te
            )
            seed_stages[st] = {"acc": round(acc, 6), "mi_bits": round(mi, 6)}
        per_seed.append(
            {
                "seed": seed,
                "online_readout_acc_b": round(online_acc, 6),
                "stages": seed_stages,
                "phys_stats": probe_te["phys_stats_by_b"][b],
                "telemetry": probe_te["telemetry_by_b"][b],
            }
        )

    for st in stage_names:
        accs = [ps["stages"][st]["acc"] for ps in per_seed]
        mis = [ps["stages"][st]["mi_bits"] for ps in per_seed]
        stage_agg[st] = {
            "acc_mean": round(float(np.mean(accs)), 6),
            "acc_sd": round(float(np.std(accs, ddof=1)), 6),
            "mi_bits_mean": round(float(np.mean(mis)), 6),
        }

    # Aggregate biophysical stats across seeds
    phys_keys = [
        k for k in per_seed[0]["phys_stats"].keys() if isinstance(per_seed[0]["phys_stats"][k], (int, float))
    ]
    phys_agg: Dict[str, Any] = {}
    for k in phys_keys:
        vals = [ps["phys_stats"][k] for ps in per_seed if ps["phys_stats"][k] is not None]
        phys_agg[k] = round(float(np.mean(vals)), 6) if vals else None
    for k in ["ais_margin_silent_trials_mV", "ais_margin_firing_trials_mV", "mean_isi_ms"]:
        vals = [ps["phys_stats"][k] for ps in per_seed if ps["phys_stats"][k] is not None]
        phys_agg[k] = round(float(np.mean(vals)), 6) if vals else None

    return {
        "pair": pair,
        "label": label,
        "instrumentation_zero_perturbation_parity": parity_ok,
        "snapshot_sha256_before_eval": snap_before.state_sha256,
        "online_readout_acc_b_mean": round(float(np.mean([ps["online_readout_acc_b"] for ps in per_seed])), 6),
        "stage_decoding_task_b": stage_agg,
        "phys_stats_mean": phys_agg,
        "per_seed": per_seed,
        "sample_trace_seed821": probe_te["sample_trace_b0"],
    }


def main() -> None:
    t0 = time.time()
    base = build_phase5c2_configs("cpu_float64")
    g_cfg = base["G_U6_DCaAP_STCConsolidated"]

    configs = {
        "linear_fix": dataclasses.replace(g_cfg, dendritic_mode="linear", routing_mode="fixed", dcaap_use_m_kinetics=False),
        "static_dcaap_fix": dataclasses.replace(g_cfg, dendritic_mode="gidon_dcaap", routing_mode="fixed", dcaap_use_m_kinetics=False),
        "dcaap_m_fix": dataclasses.replace(g_cfg, dendritic_mode="gidon_dcaap", routing_mode="fixed", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0),
        "static_dcaap_lrn": dataclasses.replace(g_cfg, dendritic_mode="gidon_dcaap", routing_mode="learned", dcaap_use_m_kinetics=False),
        "dcaap_m_lrn": dataclasses.replace(g_cfg, dendritic_mode="gidon_dcaap", routing_mode="learned", dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0),
        "B2_1_SelTag_dcaapM": dataclasses.replace(
            g_cfg,
            dendritic_mode="gidon_dcaap",
            routing_mode="learned",
            dcaap_use_m_kinetics=True,
            dcaap_tau_m_ms=2.0,
            weight_consolidation_mode="selective_tag_only",
            weight_tag_quantile_floor=0.50,
            routing_context_gating=True,
            context_signature_mode="pair_focused",
            context_infer_temp=0.05,
        ),
    }

    jobs = [(pair, lbl, cfg) for pair in PAIRS for lbl, cfg in configs.items()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(eval_config_pair, jobs))

    assert all(r["instrumentation_zero_perturbation_parity"] for r in results), "Parity violation!"

    # Separate sample traces into compressed .json.gz to keep main JSON compact
    traces_bundle: Dict[str, Any] = {}
    summary_results: Dict[str, Dict[str, Any]] = {p: {} for p in PAIRS}
    for r in results:
        pair, lbl = r["pair"], r["label"]
        traces_bundle[f"{pair}__{lbl}"] = r.pop("sample_trace_seed821")
        summary_results[pair][lbl] = r

    payload = {
        "phase": "5C.5",
        "work_packages": ["WP2_pathway_instrumentation", "WP3_passive_telemetry"],
        "seeds": SEEDS,
        "confirmation_seeds_locked": "901-910 untouched",
        "pairs": PAIRS,
        "elapsed_s": round(time.time() - t0, 2),
        "all_zero_perturbation_parity": True,
        "results": summary_results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    with gzip.open(TRACE_GZ_PATH, "wt", encoding="utf-8") as gz:
        json.dump(traces_bundle, gz)

    print(f"=== WP2+WP3 Complete in {time.time()-t0:.1f}s | all parity=True ===")
    key_stages = [
        "s1_input_4w",
        "s2_gampa_4w",
        "s3_dend_4w",
        "s4_soma_4w",
        "s5_ais_v_4w",
        "s6_ais_count_single_n0",
        "s6_ais_count_pop",
        "s6_ais_timing_single_n0",
        "s6_ais_timing_pop",
        "s8_rx_gampa_4w",
        "s8_rx_vsoma_4w",
        "s8_rx_spikes",
    ]
    for pair in PAIRS:
        print(f"\n--- {pair} (Task B, seeds 821-825) ---")
        lbls = list(configs.keys())
        print(f"{'Stage / Metric':24s} | " + " | ".join(f"{l:18s}" for l in lbls))
        print("-" * (27 + 21 * len(lbls)))
        for st in key_stages:
            vals = " | ".join(
                f"{summary_results[pair][l]['stage_decoding_task_b'][st]['acc_mean']:6.3f} (MI={summary_results[pair][l]['stage_decoding_task_b'][st]['mi_bits_mean']:.2f})"
                for l in lbls
            )
            print(f"{st:24s} | {vals}")
        for mk, fmt in [
            ("mean_ais_spikes_per_trial", "{:18.2f}"),
            ("frac_silent_trials", "{:18.3f}"),
            ("ais_margin_all_trials_mV", "{:18.2f}"),
            ("ais_margin_silent_trials_mV", "{:18.2f}"),
            ("attenuation_soma_over_dend", "{:18.3f}"),
            ("attenuation_ais_over_soma", "{:18.3f}"),
            ("mean_rx_epsp_soma_mV", "{:18.3f}"),
            ("mean_rx_spikes_per_trial", "{:18.2f}"),
        ]:
            vals = " | ".join(
                fmt.format(summary_results[pair][l]["phys_stats_mean"][mk])
                if summary_results[pair][l]["phys_stats_mean"][mk] is not None
                else f"{'N/A':>18s}"
                for l in lbls
            )
            print(f"{mk:24s} | {vals}")


if __name__ == "__main__":
    main()
