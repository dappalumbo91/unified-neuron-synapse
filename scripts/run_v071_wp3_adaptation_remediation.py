"""v0.7.1 Work Package 3: Adaptation Remediation (Cap 4).

Diagnoses the v0.7.0 UAN_STP_AdEx pre-shift 0.500 collapse and executes the
predeclared non-saturated Weber-Fechner background-shift sensory adaptation
benchmark per docs/validation/V0_7_1_REMEDIATION_PROTOCOL.md.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from run_v070_caps_1_2_4 import (
    SEEDS_10,
    _gen_cap4_dataset as _gen_v070_cap4_dataset,
    _run_batched_cap4_uan as _run_v070_cap4_uan,
    count_params,
    summarize,
    train_eval_gru,
    train_eval_mlp,
)


def diagnose_v070_cap4_preshift() -> Dict[str, Any]:
    """Read-only root-cause verification of v0.7.0 UAN_STP_AdEx pre-shift 0.500 collapse."""
    rng = np.random.default_rng(101 + 4200)
    sp_te, y_te = _gen_v070_cap4_dataset(rng, 40, T_pre=120, T_post=160)
    B, T, _ = sp_te.shape
    cfg = NeuronConfig(
        point_neuron=False, num_dendrites=2, spike_mode="adex",
        c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
        g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
        v_thresh_ais_mV=-48.0, delta_t_ais_mV=2.0, b_ais_pA=45.0, tau_w_ais_ms=100.0, t_ref_ms=2.0,
        g_axial_dend_soma_nS=12.0, g_axial_soma_ais_nS=100.0,
    )
    n0 = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"), batch_size=B, device="cpu")
    n1 = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"), batch_size=B, device="cpu")
    g0 = torch.zeros((B, n0.n_comp), dtype=torch.float64)
    g1 = torch.zeros((B, n1.n_comp), dtype=torch.float64)
    x0 = torch.ones((B,), dtype=torch.float64)
    x1 = torch.ones((B,), dtype=torch.float64)
    d_ampa = math.exp(-0.5 / 5.0)
    d_rec = math.exp(-0.5 / 120.0)
    u_stp = 0.45
    g_bar = 18.0 / u_stp
    sp_t = torch.tensor(sp_te, dtype=torch.float64)
    pre_c0 = np.zeros(B); pre_c1 = np.zeros(B)
    post_c0 = np.zeros(B); post_c1 = np.zeros(B)
    vmax_pre0 = np.full(B, -1e9); vmax_post0 = np.full(B, -1e9)
    x0_pre_end = np.zeros(B); x0_post_end = np.zeros(B)
    for t in range(T):
        g0.mul_(d_ampa); g1.mul_(d_ampa)
        x0 = 1.0 - (1.0 - x0) * d_rec; x1 = 1.0 - (1.0 - x1) * d_rec
        r0 = sp_t[:, t, 0] * (u_stp * x0); r1 = sp_t[:, t, 1] * (u_stp * x1)
        x0 = torch.clamp(x0 - r0, 0.05, 1.0); x1 = torch.clamp(x1 - r1, 0.05, 1.0)
        g0[:, 0] += r0 * g_bar; g1[:, 0] += r1 * g_bar
        o0 = n0.step(g_ampa_nS=g0, dt_ms=0.5); o1 = n1.step(g_ampa_nS=g1, dt_ms=0.5)
        if t < 120:
            pre_c0 += o0.spikes.numpy(); pre_c1 += o1.spikes.numpy()
            vmax_pre0 = np.maximum(vmax_pre0, o0.v_mV[:, n0.soma_idx].numpy())
            if t == 119:
                x0_pre_end = x0.numpy().copy()
        else:
            post_c0 += o0.spikes.numpy(); post_c1 += o1.spikes.numpy()
            vmax_post0 = np.maximum(vmax_post0, o0.v_mV[:, n0.soma_idx].numpy())
            if t == T - 1:
                x0_post_end = x0.numpy().copy()
    pre_pred = (pre_c1 > pre_c0).astype(np.int64)
    post_pred = (post_c1 > post_c0).astype(np.int64)
    return {
        "seed": 101,
        "pre_shift_acc": float(np.mean(pre_pred == y_te)),
        "post_shift_acc": float(np.mean(post_pred == y_te)),
        "frac_predicted_class_0_pre": float(np.mean(pre_pred == 0)),
        "frac_predicted_class_0_post": float(np.mean(post_pred == 0)),
        "max_spikes_pre": int(max(pre_c0.max(), pre_c1.max())),
        "max_spikes_post": int(max(post_c0.max(), post_c1.max())),
        "mean_soma_vmax_pre_hi_mV": float(vmax_pre0[y_te == 0].mean()),
        "mean_soma_vmax_pre_lo_mV": float(vmax_pre0[y_te == 1].mean()),
        "mean_x_resource_pre_end_hi": float(x0_pre_end[y_te == 0].mean()),
        "mean_x_resource_pre_end_lo": float(x0_pre_end[y_te == 1].mean()),
        "mean_x_resource_post_end_hi": float(x0_post_end[y_te == 0].mean()),
        "theoretical_x_inf_at_200Hz": float(1.0 / (1.0 + 0.45 * 0.20 * 120.0)),
        "root_cause": (
            "v_thresh_ais_mV=-48 mV (4 mV higher than UAN_Fixed=-52 mV) combined with "
            "strong STP depression (u=0.45, tau_rec=120 ms -> x_inf=0.085 at 200 Hz) collapsed "
            "effective EPSP by >11x, causing 0 spikes on 100% of pre- and post-shift trials; "
            "tie-break (c1 > c0) predicted class 0 on 100% of trials -> exact 0.500 chance."
        ),
    }


def _gen_wp3_adaptation_dataset(
    rng: np.random.Generator,
    n_per_win: int = 40,
    n_wins: int = 5,
    T_pre: int = 200,
    T_post: int = 400,
    p_bg_pre: float = 0.02,
    p_bg_post: float = 0.20,
    p_sig: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    B_tot = n_per_win * n_wins
    T = T_pre + T_post
    sp = np.zeros((B_tot, T, 2), dtype=np.float64)
    y_pre = np.zeros(B_tot, dtype=np.int64)
    y_post = np.zeros(B_tot, dtype=np.int64)
    win_idx = np.zeros(B_tot, dtype=np.int64)
    for w in range(n_wins):
        for j in range(n_per_win):
            i = w * n_per_win + j
            win_idx[i] = w
            y_pre[i] = j % 2
            y_post[i] = (j // 2) % 2
            sp[i, :T_pre, 0] = (rng.random(T_pre) < p_bg_pre).astype(np.float64)
            sp[i, T_pre:, 0] = (rng.random(T_post) < p_bg_post).astype(np.float64)
            if y_pre[i] == 1:
                sp[i, 100:180, 1] = (rng.random(80) < p_sig).astype(np.float64)
            if y_post[i] == 1:
                a = T_pre + w * 80
                sp[i, a:a + 80, 1] = (rng.random(80) < p_sig).astype(np.float64)
    return sp, y_pre, y_post, win_idx


def _run_wp3_uan_variant(
    sp_tr: np.ndarray,
    y_tr_pre: np.ndarray,
    sp_te: np.ndarray,
    y_te_pre: np.ndarray,
    y_te_post: np.ndarray,
    win_idx_te: np.ndarray,
    mode: str,
    T_pre: int = 200,
    dt_ms: float = 0.5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    use_stp = mode in ("UAN_STP_AdEx", "UAN_STP_Only")
    use_adex_adapt = mode in ("UAN_STP_AdEx", "UAN_AdEx_Only")
    u_stp = 0.28 if use_stp else 1.0
    tau_rec = 120.0 if use_stp else 0.0
    b_ais = 25.0 if use_adex_adapt else 0.0

    if mode == "P0_LIF":
        cfg = NeuronConfig(
            point_neuron=True, num_dendrites=0, spike_mode="lif",
            c_soma_pF=50.0, g_leak_soma_nS=4.0, v_thresh_ais_mV=-52.0, v_reset_ais_mV=-70.0, t_ref_ms=3.0,
        )
        n_total = 4
    else:
        cfg = NeuronConfig(
            point_neuron=False, num_dendrites=2, spike_mode="adex",
            c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
            g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
            v_thresh_ais_mV=-52.0, delta_t_ais_mV=2.0, b_ais_pA=b_ais, tau_w_ais_ms=100.0, t_ref_ms=3.0,
            g_axial_dend_soma_nS=12.0, g_axial_soma_ais_nS=100.0,
        )
        n_total = 6 + (2 if use_stp else 0) + (2 if use_adex_adapt else 0)

    def _sim(spikes: np.ndarray) -> np.ndarray:
        B, T, _ = spikes.shape
        solver = SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64")
        neuron = UnifiedNeuronV1(cfg, solver=solver, batch_size=B, device="cpu")
        nc = neuron.n_comp
        g = torch.zeros((B, nc), dtype=torch.float64)
        x0 = torch.ones((B,), dtype=torch.float64)
        d_ampa = math.exp(-dt_ms / 5.0)
        d_rec = math.exp(-dt_ms / tau_rec) if tau_rec > 0.0 else 0.0
        g_bg = (20.0 / u_stp) if use_stp else 20.0
        g_sig = 22.0
        sp_t = torch.tensor(spikes, dtype=torch.float64)
        spk = np.zeros((B, T), dtype=np.float64)
        for t in range(T):
            g.mul_(d_ampa)
            if use_stp:
                x0 = 1.0 - (1.0 - x0) * d_rec
                r0 = sp_t[:, t, 0] * (u_stp * x0)
                x0 = torch.clamp(x0 - r0, 0.05, 1.0)
            else:
                r0 = sp_t[:, t, 0]
            g[:, 0] += r0 * g_bg
            if nc > 1:
                g[:, 1] += sp_t[:, t, 1] * g_sig
            else:
                g[:, 0] += sp_t[:, t, 1] * g_sig
            o = neuron.step(g_ampa_nS=g, dt_ms=dt_ms)
            spk[:, t] = o.spikes.detach().numpy()
        return spk

    # Calibrate fixed readout threshold strictly on pre-shift training trials
    spk_tr = _sim(sp_tr[:, :T_pre, :])
    tr_cnt = spk_tr[:, 100:180].sum(axis=1)
    best_th, best_acc = 0.5, -1.0
    for th in np.arange(0.5, float(tr_cnt.max()) + 1.5, 1.0):
        a = float(np.mean((tr_cnt >= th).astype(np.int64) == y_tr_pre))
        if a > best_acc:
            best_acc = a
            best_th = float(th)

    spk_te = _sim(sp_te)
    pre_cnt_te = spk_te[:, 100:180].sum(axis=1)
    pre_acc = float(np.mean((pre_cnt_te >= best_th).astype(np.int64) == y_te_pre))

    traj: List[float] = []
    for w in range(5):
        m = (win_idx_te == w)
        a = T_pre + w * 80
        cnt = spk_te[m, a:a + 80].sum(axis=1)
        traj.append(float(np.mean((cnt >= best_th).astype(np.int64) == y_te_post[m])))

    imm_acc = traj[0]
    ss_acc = float(np.mean(traj[2:]))
    cum_err = float(1.0 - np.mean(traj))
    rec_time_ms = float("nan")
    for w, acc_w in enumerate(traj):
        if acc_w >= 0.80:
            rec_time_ms = float((w + 0.5) * 40.0)
            break

    return {
        "trainable_params": 1,
        "total_params": n_total,
        "directed_edges": 2,
        "calibrated_threshold_spikes": best_th,
        "pre_shift_acc": pre_acc,
        "immediate_post_shift_acc": imm_acc,
        "steady_state_post_shift_acc": ss_acc,
        "recovery_trajectory": traj,
        "recovery_time_ms": None if math.isnan(rec_time_ms) else rec_time_ms,
        "cumulative_post_shift_error": cum_err,
        "wall_s": time.perf_counter() - t0,
        "device": "cpu (1-thread float64 batched)",
    }


def _wp3_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    T_pre = 200
    sp_tr, y_tr_pre, _, _ = _gen_wp3_adaptation_dataset(np.random.default_rng(seed + 14100), n_per_win=20, n_wins=5)
    sp_te, y_te_pre, y_te_post, win_idx_te = _gen_wp3_adaptation_dataset(np.random.default_rng(seed + 14200), n_per_win=40, n_wins=5)

    res: Dict[str, Any] = {}
    for mode in ["UAN_STP_AdEx", "UAN_STP_Only", "UAN_AdEx_Only", "UAN_Fixed", "P0_LIF"]:
        res[mode] = _run_wp3_uan_variant(sp_tr, y_tr_pre, sp_te, y_te_pre, y_te_post, win_idx_te, mode, T_pre=T_pre)

    # ParamMatched_MLP_7p trained on pre-shift [100:180] window counts
    X_tr_pre = sp_tr[:, 100:180, :].sum(axis=1)
    X_te_pre = sp_te[:, 100:180, :].sum(axis=1)
    extra_mlp = {}
    for w in range(5):
        m = (win_idx_te == w)
        a = T_pre + w * 80
        extra_mlp[f"w{w}"] = (sp_te[m, a:a + 80, :].sum(axis=1), y_te_post[m])
    pm = train_eval_mlp(X_tr_pre, y_tr_pre, X_te_pre, y_te_pre, seed, hidden=1, epochs=120, lr=0.05, extra_evals=extra_mlp)
    traj_pm = [pm["extra_evals"][f"w{w}"] for w in range(5)]
    rec_pm = next((float((w + 0.5) * 40.0) for w, aw in enumerate(traj_pm) if aw >= 0.80), None)
    res["ParamMatched_MLP_7p"] = {
        "trainable_params": pm["trainable_params"],
        "total_params": pm["total_params"],
        "directed_edges": pm["directed_edges"],
        "pre_shift_acc": pm["test_acc"],
        "immediate_post_shift_acc": traj_pm[0],
        "steady_state_post_shift_acc": float(np.mean(traj_pm[2:])),
        "recovery_trajectory": traj_pm,
        "recovery_time_ms": rec_pm,
        "cumulative_post_shift_error": float(1.0 - np.mean(traj_pm)),
        "wall_s": pm["wall_s"],
        "device": pm["device"],
    }

    # Conv_GRU_194p trained on pre-shift [100:180] sequence window
    extra_gru = {}
    for w in range(5):
        m = (win_idx_te == w)
        a = T_pre + w * 80
        extra_gru[f"w{w}"] = (sp_te[m, a:a + 80, :], y_te_post[m])
    gru = train_eval_gru(sp_tr[:, 100:180, :], y_tr_pre, sp_te[:, 100:180, :], y_te_pre, seed, hidden=6, epochs=30, lr=0.03, extra_evals=extra_gru)
    traj_gru = [gru["extra_evals"][f"w{w}"] for w in range(5)]
    rec_gru = next((float((w + 0.5) * 40.0) for w, aw in enumerate(traj_gru) if aw >= 0.80), None)
    res["Conv_GRU_194p"] = {
        "trainable_params": gru["trainable_params"],
        "total_params": gru["total_params"],
        "directed_edges": gru["directed_edges"],
        "pre_shift_acc": gru["test_acc"],
        "immediate_post_shift_acc": traj_gru[0],
        "steady_state_post_shift_acc": float(np.mean(traj_gru[2:])),
        "recovery_trajectory": traj_gru,
        "recovery_time_ms": rec_gru,
        "cumulative_post_shift_error": float(1.0 - np.mean(traj_gru)),
        "wall_s": gru["wall_s"],
        "device": gru["device"],
    }
    return seed, res


def run_wp3() -> Dict[str, Any]:
    print("[WP3: Adaptation Remediation] Running v0.7.0 diagnosis + 10-seed redesigned Cap 4...", flush=True)
    diag = diagnose_v070_cap4_preshift()
    conds = ["UAN_STP_AdEx", "UAN_STP_Only", "UAN_AdEx_Only", "UAN_Fixed", "P0_LIF", "ParamMatched_MLP_7p", "Conv_GRU_194p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, r in ex.map(_wp3_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]

    summary: Dict[str, Any] = {}
    for c in conds:
        pre_l = [per_seed[c][str(s)]["pre_shift_acc"] for s in SEEDS_10]
        imm_l = [per_seed[c][str(s)]["immediate_post_shift_acc"] for s in SEEDS_10]
        ss_l = [per_seed[c][str(s)]["steady_state_post_shift_acc"] for s in SEEDS_10]
        err_l = [per_seed[c][str(s)]["cumulative_post_shift_error"] for s in SEEDS_10]
        traj_mat = np.asarray([per_seed[c][str(s)]["recovery_trajectory"] for s in SEEDS_10], dtype=np.float64)
        rec_vals = [per_seed[c][str(s)]["recovery_time_ms"] for s in SEEDS_10 if per_seed[c][str(s)]["recovery_time_ms"] is not None]
        summary[c] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "pre_shift_acc": summarize(pre_l),
            "immediate_post_shift_acc": summarize(imm_l),
            "steady_state_post_shift_acc": summarize(ss_l),
            "cumulative_post_shift_error": summarize(err_l),
            "recovery_trajectory_mean": [float(x) for x in traj_mat.mean(axis=0)],
            "recovery_trajectory_sd": [float(x) for x in traj_mat.std(axis=0, ddof=1)],
            "recovered_seeds_ge_080": len(rec_vals),
            "recovery_time_ms": summarize(rec_vals) if rec_vals else None,
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
        print(
            f"  [WP3] {c:20s}: pre={summary[c]['pre_shift_acc']['mean']:.3f}, "
            f"imm={summary[c]['immediate_post_shift_acc']['mean']:.3f}, "
            f"ss={summary[c]['steady_state_post_shift_acc']['mean']:.3f}, "
            f"cum_err={summary[c]['cumulative_post_shift_error']['mean']:.3f}, "
            f"rec={summary[c]['recovered_seeds_ge_080']}/10",
            flush=True,
        )

    stp = summary["UAN_STP_AdEx"]
    best_null_ss = max(summary["UAN_Fixed"]["steady_state_post_shift_acc"]["mean"], summary["P0_LIF"]["steady_state_post_shift_acc"]["mean"])
    best_null_err = min(summary["UAN_Fixed"]["cumulative_post_shift_error"]["mean"], summary["P0_LIF"]["cumulative_post_shift_error"]["mean"])
    passed_pre = stp["pre_shift_acc"]["mean"] >= 0.85
    passed_post = (
        stp["steady_state_post_shift_acc"]["mean"] >= 0.80
        and (stp["steady_state_post_shift_acc"]["mean"] - best_null_ss) >= 0.15
        and (best_null_err - stp["cumulative_post_shift_error"]["mean"]) >= 0.15
    )
    passed = passed_pre and passed_post
    return {
        "work_package": "WP3_adaptation_remediation",
        "protocol_version": "v0.7.1",
        "v070_preshift_diagnosis": diag,
        "preregistered_gate": "Pre-shift >= 0.85 AND steady-state post-shift >= 0.80 AND >= +0.15 over max(UAN_Fixed, P0_LIF) AND cumulative error reduction >= 0.15",
        "passed_pre_shift_gate": passed_pre,
        "passed_post_shift_gate": passed_post,
        "passed": passed,
        "decision": "Retain" if passed else "Refine",
        "delta_ss_over_best_null": float(stp["steady_state_post_shift_acc"]["mean"] - best_null_ss),
        "cum_error_reduction_vs_best_null": float(best_null_err - stp["cumulative_post_shift_error"]["mean"]),
        "window_midpoints_ms": [20.0, 60.0, 100.0, 140.0, 180.0],
        "conditions": summary,
    }


if __name__ == "__main__":
    out_path = REPO_ROOT / "docs" / "validation" / "V0_7_1_WP3_ADAPTATION_REMEDIATION.json"
    result = run_wp3()
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"WP3_DONE -> {out_path}", flush=True)
