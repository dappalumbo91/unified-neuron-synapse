"""v0.7.1 Work Package 1: Validate Retained Capabilities (Cap 1 & Cap 2).

Strictly follows docs/validation/V0_7_1_REMEDIATION_PROTOCOL.md without modifying
any v0.7.0 artifact.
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
from scipy import stats
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse.config import ModulationConfig, NeuronConfig, SolverConfig
from unified_neuron_synapse.modulation.neuromodulation import NeuromodulatorState
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from run_v070_caps_1_2_4 import (
    SEEDS_10,
    _gen_cap1_dataset,
    _gen_cap2_dataset,
    _run_batched_neuron_cap1,
    count_params,
    load_k2_v061_profile,
    summarize,
    train_eval_mlp,
)


def train_eval_binary_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    hidden: int = 2,
    out_bias: bool = False,
    epochs: int = 160,
    lr: float = 0.04,
) -> Dict[str, Any]:
    """Genuinely parameter-matched 1-logit MLP in [9, 11] total params for 4-input binary classification."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    in_dim = X_tr.shape[1]
    model = nn.Sequential(
        nn.Linear(in_dim, hidden, bias=False),
        nn.ReLU(),
        nn.Linear(hidden, 1, bias=out_bias),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = model(torch.tensor(X_te, dtype=torch.float32)).squeeze(1)
        preds = (logits >= 0.0).to(torch.long)
        acc = float((preds == torch.tensor(y_te, dtype=torch.long)).float().mean().item())
    n_p = count_params(model)
    return {
        "trainable_params": n_p,
        "total_params": n_p,
        "directed_edges": in_dim * hidden + hidden * 1,
        "test_acc": acc,
        "wall_s": time.perf_counter() - t0,
        "device": "cpu (1-thread float32)",
    }


def _cap1_wp1_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    prof = load_k2_v061_profile()
    k2_hp = prof["selected_k2_v061_hyperparameters"]
    p0_hp = prof["reference_p0_adex_v060_hyperparameters"]

    rng_tr = np.random.default_rng(seed + 100)
    rng_va = np.random.default_rng(seed + 200)
    rng_te = np.random.default_rng(seed + 300)
    sp_tr, y_tr, _ = _gen_cap1_dataset(rng_tr, 80)
    sp_va, y_va, _ = _gen_cap1_dataset(rng_va, 40)
    sp_te, y_te, _ = _gen_cap1_dataset(rng_te, 80)

    res: Dict[str, Any] = {}
    for mode, n_edges, n_total_p in [("K2_v061_Calibrated", 4, 10), ("P0_AdEx", 4, 8)]:
        t0 = time.perf_counter()
        pv_tr, sc_tr = _run_batched_neuron_cap1(sp_tr, mode, k2_hp, p0_hp)
        pv_va, sc_va = _run_batched_neuron_cap1(sp_va, mode, k2_hp, p0_hp)
        pv_te, sc_te = _run_batched_neuron_cap1(sp_te, mode, k2_hp, p0_hp)
        score_tr = pv_tr + 2.0 * sc_tr
        score_te = pv_te + 2.0 * sc_te
        cand_ths = np.unique(np.concatenate([score_tr, [np.median(score_tr)]]))
        best_th, best_acc = float(cand_ths[0]), -1.0
        for th in cand_ths:
            a = float(np.mean((score_tr >= th).astype(np.int64) == y_tr))
            if a > best_acc:
                best_acc = a
                best_th = float(th)
        test_acc = float(np.mean((score_te >= best_th).astype(np.int64) == y_te))
        val_acc = float(np.mean(((pv_va + 2.0 * sc_va) >= best_th).astype(np.int64) == y_va))
        margin_mv = float(np.mean(pv_te[y_te == 1]) - np.mean(pv_te[y_te == 0]))
        res[mode] = {
            "trainable_params": 2,
            "total_params": n_total_p,
            "directed_edges": n_edges,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "branch_selectivity_margin_mv": margin_mv,
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (1-thread float64 batched)",
        }

    X_tr = sp_tr.sum(axis=1)
    X_te = sp_te.sum(axis=1)
    res["ParamMatched_MLP_10p"] = train_eval_binary_mlp(X_tr, y_tr, X_te, y_te, seed, hidden=2, out_bias=False)
    res["ParamMatched_MLP_11p"] = train_eval_binary_mlp(X_tr, y_tr, X_te, y_te, seed, hidden=2, out_bias=True)
    res["LargerRef_MLP_16p"] = train_eval_mlp(X_tr, y_tr, X_te, y_te, seed, hidden=2, epochs=120, lr=0.04)
    res["Conv_MLP_128p"] = train_eval_mlp(X_tr, y_tr, X_te, y_te, seed, hidden=18, epochs=120, lr=0.03)
    return seed, res


def run_wp1_cap1() -> Dict[str, Any]:
    print("[WP1 Cap 1] Running 10-seed parameter-matched comparator validation...", flush=True)
    conds = [
        "K2_v061_Calibrated",
        "P0_AdEx",
        "ParamMatched_MLP_10p",
        "ParamMatched_MLP_11p",
        "LargerRef_MLP_16p",
        "Conv_MLP_128p",
    ]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, r in ex.map(_cap1_wp1_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]

    summary: Dict[str, Any] = {}
    for c in conds:
        accs = [per_seed[c][str(s)]["test_acc"] for s in SEEDS_10]
        entry: Dict[str, Any] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "param_delta_vs_k2_pct": round(100.0 * (per_seed[c]["101"]["total_params"] - 10) / 10.0, 1),
            "within_pm15_band": abs(per_seed[c]["101"]["total_params"] - 10) <= 1.5,
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "test_acc": summarize(accs),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
        if "branch_selectivity_margin_mv" in per_seed[c]["101"]:
            entry["branch_selectivity_margin_mv"] = summarize(
                [per_seed[c][str(s)]["branch_selectivity_margin_mv"] for s in SEEDS_10]
            )
        summary[c] = entry

    k2_acc = summary["K2_v061_Calibrated"]["test_acc"]["mean"]
    p0_acc = summary["P0_AdEx"]["test_acc"]["mean"]
    pm10_acc = summary["ParamMatched_MLP_10p"]["test_acc"]["mean"]
    pm11_acc = summary["ParamMatched_MLP_11p"]["test_acc"]["mean"]
    ref16_acc = summary["LargerRef_MLP_16p"]["test_acc"]["mean"]
    passed = (k2_acc >= 0.85) and ((k2_acc - p0_acc) >= 0.15)
    print(
        f"  [WP1 Cap 1] K2={k2_acc:.3f}, P0={p0_acc:.3f}, PM_10p={pm10_acc:.3f}, "
        f"PM_11p={pm11_acc:.3f}, LargerRef_16p={ref16_acc:.3f} -> {'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    return {
        "capability": "1_signal_integration_wp1_audit",
        "k2_total_params": 10,
        "pm15_band_inclusive": [9, 11],
        "passed": passed,
        "decision": "Retain" if passed else "Refine",
        "delta_k2_minus_p0": float(k2_acc - p0_acc),
        "delta_k2_minus_pm10p": float(k2_acc - pm10_acc),
        "delta_k2_minus_pm11p": float(k2_acc - pm11_acc),
        "split": {"train": 80, "val": 40, "test": 80, "seeds": SEEDS_10},
        "conditions": summary,
    }


# =============================================================================
# WP1 CAPABILITY 2: 2x2 FACTORIAL ABLATION (OP4a MODULATION x OP4b DISINHIBITION)
# =============================================================================

def _run_cap2_factorial_cell(
    spikes: np.ndarray,
    contexts: np.ndarray,
    op4a_on: bool,
    op4b_on: bool,
    dt_ms: float = 0.5,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    B, T, _ = spikes.shape
    pyr_cfg = NeuronConfig(
        point_neuron=False, num_dendrites=2, spike_mode="adex",
        c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
        g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
        v_thresh_ais_mV=-48.0, delta_t_ais_mV=2.0, b_ais_pA=10.0, tau_w_ais_ms=100.0, t_ref_ms=2.0,
        g_axial_dend_soma_nS=12.0, g_axial_soma_ais_nS=80.0,
    )
    inter_cfg = NeuronConfig(
        point_neuron=True, num_dendrites=0, spike_mode="lif",
        c_soma_pF=30.0, g_leak_soma_nS=3.0, v_thresh_ais_mV=-52.0, v_reset_ais_mV=-70.0, t_ref_ms=1.5,
    )
    solver = SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64")
    pyr0 = UnifiedNeuronV1(pyr_cfg, solver=solver, batch_size=B, device="cpu")
    pyr1 = UnifiedNeuronV1(pyr_cfg, solver=solver, batch_size=B, device="cpu")
    sst0 = UnifiedNeuronV1(inter_cfg, solver=solver, batch_size=B, device="cpu")
    sst1 = UnifiedNeuronV1(inter_cfg, solver=solver, batch_size=B, device="cpu")
    vip0 = UnifiedNeuronV1(inter_cfg, solver=solver, batch_size=B, device="cpu")
    vip1 = UnifiedNeuronV1(inter_cfg, solver=solver, batch_size=B, device="cpu")

    # OP4a: distinct nicotinic ACh and group-I mGluR channels via NeuromodulatorState
    mod_cfg = ModulationConfig(
        ach_nicotinic=0.8 if op4a_on else 0.0,
        mglur_group1=0.6 if op4a_on else 0.0,
        ach_sst_gain=0.5,
        mglur_sst_bias_pA=80.0,
    )
    mod = NeuromodulatorState(mod_cfg)
    sst_gain = mod.sst_inhibitory_gain()
    sst_mglur_bias = mod.sst_mglur1_bias_pA()

    sp_t = torch.tensor(spikes, dtype=torch.float64)
    ctx_t = torch.tensor(contexts, dtype=torch.long)

    g_ampa_p0 = torch.zeros((B, 4), dtype=torch.float64)
    g_ampa_p1 = torch.zeros((B, 4), dtype=torch.float64)
    g_gaba_p0 = torch.zeros((B, 4), dtype=torch.float64)
    g_gaba_p1 = torch.zeros((B, 4), dtype=torch.float64)
    g_gaba_s0 = torch.zeros((B, 1), dtype=torch.float64)
    g_gaba_s1 = torch.zeros((B, 1), dtype=torch.float64)

    d_ampa = math.exp(-dt_ms / 5.0)
    d_gaba = math.exp(-dt_ms / 10.0)

    i_sst_drive = torch.full((B, 1), 160.0 + sst_mglur_bias, dtype=torch.float64)
    i_vip0 = torch.zeros((B, 1), dtype=torch.float64)
    i_vip1 = torch.zeros((B, 1), dtype=torch.float64)
    g_vip_to_sst = 40.0 if op4b_on else 0.0
    if op4b_on:
        i_vip0[ctx_t == 0, 0] = 280.0
        i_vip1[ctx_t == 1, 0] = 280.0

    cnt0 = np.zeros((B,), dtype=np.float64)
    cnt1 = np.zeros((B,), dtype=np.float64)
    vsum0 = np.zeros((B,), dtype=np.float64)
    vsum1 = np.zeros((B,), dtype=np.float64)
    att_dep = np.zeros((B,), dtype=np.float64)
    unatt_dep = np.zeros((B,), dtype=np.float64)

    g_sst_to_pyr = 28.0 * sst_gain

    for t in range(T):
        g_ampa_p0.mul_(d_ampa); g_ampa_p1.mul_(d_ampa)
        g_gaba_p0.mul_(d_gaba); g_gaba_p1.mul_(d_gaba)
        g_gaba_s0.mul_(d_gaba); g_gaba_s1.mul_(d_gaba)

        o_v0 = vip0.step(i_ext_pA=i_vip0, dt_ms=dt_ms)
        o_v1 = vip1.step(i_ext_pA=i_vip1, dt_ms=dt_ms)
        if op4b_on:
            g_gaba_s0[:, 0] += o_v0.spikes.to(torch.float64) * g_vip_to_sst
            g_gaba_s1[:, 0] += o_v1.spikes.to(torch.float64) * g_vip_to_sst

        o_s0 = sst0.step(i_ext_pA=i_sst_drive, g_gaba_a_nS=g_gaba_s0, dt_ms=dt_ms)
        o_s1 = sst1.step(i_ext_pA=i_sst_drive, g_gaba_a_nS=g_gaba_s1, dt_ms=dt_ms)

        g_gaba_p0[:, 0] += o_s0.spikes.to(torch.float64) * g_sst_to_pyr
        g_gaba_p1[:, 0] += o_s0.spikes.to(torch.float64) * g_sst_to_pyr
        g_gaba_p0[:, 1] += o_s1.spikes.to(torch.float64) * g_sst_to_pyr
        g_gaba_p1[:, 1] += o_s1.spikes.to(torch.float64) * g_sst_to_pyr

        g_ampa_p0[:, 0] += sp_t[:, t, 0] * 14.0
        g_ampa_p1[:, 0] += sp_t[:, t, 1] * 14.0
        g_ampa_p0[:, 1] += sp_t[:, t, 2] * 14.0
        g_ampa_p1[:, 1] += sp_t[:, t, 3] * 14.0

        o_p0 = pyr0.step(g_ampa_nS=g_ampa_p0, g_gaba_a_nS=g_gaba_p0, dt_ms=dt_ms)
        o_p1 = pyr1.step(g_ampa_nS=g_ampa_p1, g_gaba_a_nS=g_gaba_p1, dt_ms=dt_ms)

        cnt0 += o_p0.spikes.detach().numpy().astype(np.float64)
        cnt1 += o_p1.spikes.detach().numpy().astype(np.float64)
        vsum0 += o_p0.v_mV[:, pyr0.soma_idx].detach().numpy()
        vsum1 += o_p1.v_mV[:, pyr1.soma_idx].detach().numpy()

        d0_dep = np.maximum(0.0, 0.5 * (o_p0.v_mV[:, 0].detach().numpy() + o_p1.v_mV[:, 0].detach().numpy()) + 70.0)
        d1_dep = np.maximum(0.0, 0.5 * (o_p0.v_mV[:, 1].detach().numpy() + o_p1.v_mV[:, 1].detach().numpy()) + 70.0)
        att_dep += np.where(contexts == 0, d0_dep, d1_dep)
        unatt_dep += np.where(contexts == 0, d1_dep, d0_dep)

    preds = np.where(cnt0 != cnt1, (cnt1 > cnt0).astype(np.int64), (vsum1 > vsum0).astype(np.int64))
    snr_db = float(20.0 * math.log10((np.mean(att_dep) + 1e-6) / (np.mean(unatt_dep) + 1e-6)))
    mod_meta = {
        "ach_nicotinic": mod.ach_nicotinic,
        "mglur_group1": mod.mglur_group1,
        "sst_inhibitory_gain": sst_gain,
        "sst_mglur1_bias_pA": sst_mglur_bias,
    }
    return preds, snr_db, mod_meta


def _cap2_wp1_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    rng_va = np.random.default_rng(seed + 1200)
    rng_te = np.random.default_rng(seed + 1300)
    sp_va, y_va, ctx_va = _gen_cap2_dataset(rng_va, 30)
    sp_te, y_te, ctx_te = _gen_cap2_dataset(rng_te, 60)

    cells = [
        ("OP4a_Off__OP4b_Off", False, False, 8),
        ("OP4a_On__OP4b_Off", True, False, 10),
        ("OP4a_Off__OP4b_On", False, True, 10),
        ("OP4a_On__OP4b_On", True, True, 12),
    ]
    res: Dict[str, Any] = {}
    for cname, a_on, b_on, n_total in cells:
        t0 = time.perf_counter()
        preds_te, snr_db, mod_meta = _run_cap2_factorial_cell(sp_te, ctx_te, op4a_on=a_on, op4b_on=b_on)
        preds_va, _, _ = _run_cap2_factorial_cell(sp_va, ctx_va, op4a_on=a_on, op4b_on=b_on)
        res[cname] = {
            "op4a_on": a_on,
            "op4b_on": b_on,
            "trainable_params": 0,
            "total_params": n_total,
            "directed_edges": 10 if b_on else 8,
            "val_acc": float(np.mean(preds_va == y_va)),
            "test_acc": float(np.mean(preds_te == y_te)),
            "dendritic_snr_db": snr_db,
            "modulation_channels": mod_meta,
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (1-thread float64 batched)",
        }
    return seed, res


def _effect_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(len(arr))
    t_res = stats.ttest_1samp(arr, 0.0)
    t_val = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
    p_val = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return {
        "mean": mean,
        "sd": sd,
        "ci95_low": float(mean - t_crit * se),
        "ci95_high": float(mean + t_crit * se),
        "t_stat": t_val,
        "p_value": p_val,
    }


def run_wp1_cap2() -> Dict[str, Any]:
    print("[WP1 Cap 2] Running 10-seed 2x2 factorial ablation (OP4a x OP4b)...", flush=True)
    cell_names = [
        "OP4a_Off__OP4b_Off",
        "OP4a_On__OP4b_Off",
        "OP4a_Off__OP4b_On",
        "OP4a_On__OP4b_On",
    ]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in cell_names}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, r in ex.map(_cap2_wp1_one_seed, SEEDS_10):
            for c in cell_names:
                per_seed[c][str(s)] = r[c]

    summary: Dict[str, Any] = {}
    for c in cell_names:
        accs = [per_seed[c][str(s)]["test_acc"] for s in SEEDS_10]
        snrs = [per_seed[c][str(s)]["dendritic_snr_db"] for s in SEEDS_10]
        summary[c] = {
            "op4a_on": per_seed[c]["101"]["op4a_on"],
            "op4b_on": per_seed[c]["101"]["op4b_on"],
            "trainable_params": 0,
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "modulation_channels": per_seed[c]["101"]["modulation_channels"],
            "test_acc": summarize(accs),
            "dendritic_snr_db": summarize(snrs),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }

    # Per-seed factorial contrasts
    acc_00 = [per_seed["OP4a_Off__OP4b_Off"][str(s)]["test_acc"] for s in SEEDS_10]
    acc_10 = [per_seed["OP4a_On__OP4b_Off"][str(s)]["test_acc"] for s in SEEDS_10]
    acc_01 = [per_seed["OP4a_Off__OP4b_On"][str(s)]["test_acc"] for s in SEEDS_10]
    acc_11 = [per_seed["OP4a_On__OP4b_On"][str(s)]["test_acc"] for s in SEEDS_10]

    snr_00 = [per_seed["OP4a_Off__OP4b_Off"][str(s)]["dendritic_snr_db"] for s in SEEDS_10]
    snr_10 = [per_seed["OP4a_On__OP4b_Off"][str(s)]["dendritic_snr_db"] for s in SEEDS_10]
    snr_01 = [per_seed["OP4a_Off__OP4b_On"][str(s)]["dendritic_snr_db"] for s in SEEDS_10]
    snr_11 = [per_seed["OP4a_On__OP4b_On"][str(s)]["dendritic_snr_db"] for s in SEEDS_10]

    main_op4a_acc = [0.5 * ((a10 - a00) + (a11 - a01)) for a00, a10, a01, a11 in zip(acc_00, acc_10, acc_01, acc_11)]
    main_op4b_acc = [0.5 * ((a01 - a00) + (a11 - a10)) for a00, a10, a01, a11 in zip(acc_00, acc_10, acc_01, acc_11)]
    inter_acc = [a11 - a10 - a01 + a00 for a00, a10, a01, a11 in zip(acc_00, acc_10, acc_01, acc_11)]

    main_op4a_snr = [0.5 * ((s10 - s00) + (s11 - s01)) for s00, s10, s01, s11 in zip(snr_00, snr_10, snr_01, snr_11)]
    main_op4b_snr = [0.5 * ((s01 - s00) + (s11 - s10)) for s00, s10, s01, s11 in zip(snr_00, snr_10, snr_01, snr_11)]
    inter_snr = [s11 - s10 - s01 + s00 for s00, s10, s01, s11 in zip(snr_00, snr_10, snr_01, snr_11)]

    effects = {
        "accuracy": {
            "main_effect_OP4a_modulation": _effect_stats(main_op4a_acc),
            "main_effect_OP4b_disinhibition": _effect_stats(main_op4b_acc),
            "interaction_OP4a_x_OP4b": _effect_stats(inter_acc),
            "simple_effect_OP4a_given_OP4b_Off": _effect_stats([a10 - a00 for a00, a10 in zip(acc_00, acc_10)]),
            "simple_effect_OP4a_given_OP4b_On": _effect_stats([a11 - a01 for a01, a11 in zip(acc_01, acc_11)]),
            "simple_effect_OP4b_given_OP4a_Off": _effect_stats([a01 - a00 for a00, a01 in zip(acc_00, acc_01)]),
            "simple_effect_OP4b_given_OP4a_On": _effect_stats([a11 - a10 for a10, a11 in zip(acc_10, acc_11)]),
        },
        "dendritic_snr_db": {
            "main_effect_OP4a_modulation": _effect_stats(main_op4a_snr),
            "main_effect_OP4b_disinhibition": _effect_stats(main_op4b_snr),
            "interaction_OP4a_x_OP4b": _effect_stats(inter_snr),
        },
    }

    print(
        f"  [WP1 Cap 2] (0,0)={summary['OP4a_Off__OP4b_Off']['test_acc']['mean']:.3f}, "
        f"(1,0)={summary['OP4a_On__OP4b_Off']['test_acc']['mean']:.3f}, "
        f"(0,1)={summary['OP4a_Off__OP4b_On']['test_acc']['mean']:.3f}, "
        f"(1,1)={summary['OP4a_On__OP4b_On']['test_acc']['mean']:.3f} | "
        f"Main_OP4a={effects['accuracy']['main_effect_OP4a_modulation']['mean']:+.4f}, "
        f"Main_OP4b={effects['accuracy']['main_effect_OP4b_disinhibition']['mean']:+.4f}, "
        f"Inter={effects['accuracy']['interaction_OP4a_x_OP4b']['mean']:+.4f}",
        flush=True,
    )
    return {
        "capability": "2_selective_processing_wp1_2x2_ablation",
        "split": {"train": 60, "val": 30, "test": 60, "seeds": SEEDS_10},
        "cells": summary,
        "factorial_effects": effects,
    }


if __name__ == "__main__":
    out_path = REPO_ROOT / "docs" / "validation" / "V0_7_1_WP1_RETAINED_VALIDATION.json"
    result = {
        "work_package": "WP1_validate_retained_capabilities",
        "protocol_version": "v0.7.1",
        "cap1_signal_integration": run_wp1_cap1(),
        "cap2_selective_processing_2x2": run_wp1_cap2(),
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"WP1_DONE -> {out_path}", flush=True)
