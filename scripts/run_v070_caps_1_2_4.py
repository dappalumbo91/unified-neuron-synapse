"""v0.7.0 Seven-Capability Benchmark Campaign (Part 1: Caps 1, 2, 4 & Runtime).

Executes Capabilities 1 (Signal Integration), 2 (Selective Processing),
4 (Adaptation), and the hardware-normalized runtime benchmark strictly per:
  docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from unified_neuron_synapse.config import (  # noqa: E402
    NeuronConfig,
    SolverConfig,
)
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1  # noqa: E402

SEEDS_10 = list(range(101, 111))


def summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def load_k2_v061_profile() -> Dict[str, Any]:
    p = REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_k2_calibrated_v0.6.1.json"
    return json.loads(p.read_text(encoding="utf-8"))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sample_gpu_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def train_eval_linear(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    seed: int, n_classes: int = 2, bias: bool = False,
    epochs: int = 60, lr: float = 0.08,
    extra_evals: Dict[str, Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    in_dim = X_tr.shape[1]
    model = nn.Linear(in_dim, n_classes, bias=bias)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((model(torch.tensor(X_te, dtype=torch.float32)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_evals:
            for k, (xe, ye) in extra_evals.items():
                extras[k] = float((model(torch.tensor(xe, dtype=torch.float32)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
    wall_s = time.perf_counter() - t0
    return {
        "trainable_params": count_params(model),
        "total_params": count_params(model),
        "directed_edges": in_dim * n_classes,
        "test_acc": acc,
        "extra_evals": extras,
        "wall_s": wall_s,
        "device": "cpu (1-thread float32)",
    }


def train_eval_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    seed: int, hidden: int = 16, n_classes: int = 2,
    epochs: int = 80, lr: float = 0.03,
    extra_evals: Dict[str, Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    in_dim = X_tr.shape[1]
    model = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((model(torch.tensor(X_te, dtype=torch.float32)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_evals:
            for k, (xe, ye) in extra_evals.items():
                extras[k] = float((model(torch.tensor(xe, dtype=torch.float32)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
    wall_s = time.perf_counter() - t0
    return {
        "trainable_params": count_params(model),
        "total_params": count_params(model),
        "directed_edges": in_dim * hidden + hidden * n_classes,
        "test_acc": acc,
        "extra_evals": extras,
        "wall_s": wall_s,
        "device": "cpu (1-thread float32)",
    }


def train_eval_gru(
    seqs_tr: np.ndarray, y_tr: np.ndarray,
    seqs_te: np.ndarray, y_te: np.ndarray,
    seed: int, hidden: int = 6, n_classes: int = 2,
    epochs: int = 35, lr: float = 0.03,
    extra_evals: Dict[str, Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    in_dim = seqs_tr.shape[2]

    class GRUClf(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(in_dim, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, n_classes)

        def forward(self, x):
            _, h = self.gru(x)
            return self.fc(h[-1])

    model = GRUClf()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(seqs_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((model(torch.tensor(seqs_te, dtype=torch.float32)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_evals:
            for k, (xe, ye) in extra_evals.items():
                extras[k] = float((model(torch.tensor(xe, dtype=torch.float32)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
    wall_s = time.perf_counter() - t0
    return {
        "trainable_params": count_params(model),
        "total_params": count_params(model),
        "directed_edges": in_dim * hidden + hidden * hidden + hidden * n_classes,
        "test_acc": acc,
        "extra_evals": extras,
        "wall_s": wall_s,
        "device": "cpu (1-thread float32)",
    }


def _gen_cap1_dataset(rng: np.random.Generator, n_trials: int, T: int = 120, dt_ms: float = 0.5):
    spikes = np.zeros((n_trials, T, 4), dtype=np.float64)
    labels = np.zeros((n_trials,), dtype=np.int64)
    subtypes = []
    for i in range(n_trials):
        y = i % 2
        labels[i] = y
        t_center = rng.uniform(14.0, 26.0)
        b = int(rng.integers(0, 2))
        if y == 1:
            subtypes.append("clustered_off_branch_inh")
            exc_times = t_center + rng.uniform(-3.0, 3.0, size=10)
            inh_times = t_center + rng.uniform(-3.0, 3.0, size=6)
            for tm in exc_times:
                spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 4)), b] += 1.0
            for tm in inh_times:
                spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 4)), 2 + (1 - b)] += 1.0
        else:
            if (i // 2) % 2 == 0:
                subtypes.append("distributed_exc")
                for ch in (0, 1):
                    for tm in t_center + rng.uniform(-3.0, 3.0, size=5):
                        spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 4)), ch] += 1.0
                    for tm in t_center + rng.uniform(-3.0, 3.0, size=3):
                        spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 4)), 2 + ch] += 1.0
            else:
                subtypes.append("on_branch_shunting")
                for tm in t_center + rng.uniform(-3.0, 3.0, size=10):
                    spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 4)), b] += 1.0
                for tm in t_center + rng.uniform(-3.0, 3.0, size=6):
                    spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 4)), 2 + b] += 1.0
    perm = rng.permutation(n_trials)
    return spikes[perm], labels[perm], [subtypes[j] for j in perm]


def _run_batched_neuron_cap1(
    spikes: np.ndarray, mode: str, k2_hp: Dict[str, Any], p0_hp: Dict[str, Any], dt_ms: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    B, T, _ = spikes.shape
    v_rest = -70.0
    if mode == "K2_v061_Calibrated":
        cfg = NeuronConfig(
            point_neuron=False, num_dendrites=2, spike_mode="adex", e_leak_mV=v_rest,
            v_thresh_ais_mV=-50.0 + float(k2_hp["v_thresh_offset"]),
            delta_t_ais_mV=float(k2_hp["delta_t"]),
            a_ais_nS=float(k2_hp["a_ais"]),
            b_ais_pA=float(k2_hp["b_ais"]),
            tau_w_ais_ms=float(k2_hp["tau_w"]),
            t_ref_ms=float(k2_hp["t_ref"]),
            g_axial_dend_soma_nS=float(k2_hp["g_ds"]),
            g_axial_soma_ais_nS=float(k2_hp["g_sa"]),
            c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
            g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
        )
    else:
        cfg = NeuronConfig(
            point_neuron=True, num_dendrites=0, spike_mode="adex", e_leak_mV=v_rest,
            v_thresh_ais_mV=-50.0 + float(p0_hp["v_thresh_offset"]),
            delta_t_ais_mV=float(p0_hp["delta_t"]),
            a_ais_nS=float(p0_hp["a_ais"]),
            b_ais_pA=float(p0_hp["b_ais"]),
            tau_w_ais_ms=float(p0_hp["tau_w"]),
            t_ref_ms=float(p0_hp["t_ref"]),
            c_soma_pF=123.0, g_leak_soma_nS=7.0,
        )

    neuron = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64"), batch_size=B, device="cpu")
    n_comp = neuron.n_comp
    g_ampa = torch.zeros((B, n_comp), dtype=torch.float64)
    g_nmda = torch.zeros((B, n_comp), dtype=torch.float64)
    g_gaba = torch.zeros((B, n_comp), dtype=torch.float64)
    d_ampa = math.exp(-dt_ms / 5.0)
    d_nmda = math.exp(-dt_ms / 40.0)
    d_gaba = math.exp(-dt_ms / 8.0)

    sp_t = torch.tensor(spikes, dtype=torch.float64)
    peak_v = np.full((B,), -1e9, dtype=np.float64)
    sp_cnt = np.zeros((B,), dtype=np.float64)

    for t in range(T):
        g_ampa.mul_(d_ampa); g_nmda.mul_(d_nmda); g_gaba.mul_(d_gaba)
        if mode == "K2_v061_Calibrated":
            g_ampa[:, 0] += sp_t[:, t, 0] * 3.5
            g_nmda[:, 0] += sp_t[:, t, 0] * 6.0
            g_ampa[:, 1] += sp_t[:, t, 1] * 3.5
            g_nmda[:, 1] += sp_t[:, t, 1] * 6.0
            g_gaba[:, 0] += sp_t[:, t, 2] * 14.0
            g_gaba[:, 1] += sp_t[:, t, 3] * 14.0
        else:
            g_ampa[:, 0] += (sp_t[:, t, 0] + sp_t[:, t, 1]) * 3.5
            g_nmda[:, 0] += (sp_t[:, t, 0] + sp_t[:, t, 1]) * 6.0
            g_gaba[:, 0] += (sp_t[:, t, 2] + sp_t[:, t, 3]) * 14.0

        out = neuron.step(g_ampa_nS=g_ampa, g_nmda_nS=g_nmda, g_gaba_a_nS=g_gaba, dt_ms=dt_ms)
        vs = out.v_mV[:, neuron.soma_idx].detach().numpy()
        peak_v = np.maximum(peak_v, vs)
        sp_cnt += out.spikes.detach().numpy().astype(np.float64)

    return peak_v, sp_cnt


def _cap1_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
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
        wall_s = time.perf_counter() - t0
        res[mode] = {
            "trainable_params": 2,
            "total_params": n_total_p,
            "directed_edges": n_edges,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "branch_selectivity_margin_mv": margin_mv,
            "mean_peak_v_y1_mv": float(np.mean(pv_te[y_te == 1])),
            "mean_peak_v_y0_mv": float(np.mean(pv_te[y_te == 0])),
            "wall_s": wall_s,
            "device": "cpu (1-thread float64 batched)",
        }

    X_tr = sp_tr.sum(axis=1)
    X_te = sp_te.sum(axis=1)
    res["ParamMatched_MLP_16p"] = train_eval_mlp(X_tr, y_tr, X_te, y_te, seed, hidden=2, epochs=120, lr=0.04)
    res["Conv_MLP_128p"] = train_eval_mlp(X_tr, y_tr, X_te, y_te, seed, hidden=18, epochs=120, lr=0.03)
    return seed, res


def run_cap1() -> Dict[str, Any]:
    print("[Cap 1: Signal Integration] Running 10 seeds...", flush=True)
    conds = ["K2_v061_Calibrated", "P0_AdEx", "ParamMatched_MLP_16p", "Conv_MLP_128p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, r in ex.map(_cap1_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
    summary = {}
    for c in conds:
        accs = [per_seed[c][str(s)]["test_acc"] for s in SEEDS_10]
        entry: Dict[str, Any] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "test_acc": summarize(accs),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
        if "branch_selectivity_margin_mv" in per_seed[c]["101"]:
            entry["branch_selectivity_margin_mv"] = summarize([per_seed[c][str(s)]["branch_selectivity_margin_mv"] for s in SEEDS_10])
        summary[c] = entry
    k2_acc = summary["K2_v061_Calibrated"]["test_acc"]["mean"]
    p0_acc = summary["P0_AdEx"]["test_acc"]["mean"]
    passed = (k2_acc >= 0.85) and ((k2_acc - p0_acc) >= 0.15)
    decision = "Retain" if passed else ("Refine" if k2_acc > p0_acc else "Reject")
    print(f"  [Cap 1] K2={k2_acc:.3f}, P0={p0_acc:.3f}, PM_MLP={summary['ParamMatched_MLP_16p']['test_acc']['mean']:.3f}, Conv_MLP={summary['Conv_MLP_128p']['test_acc']['mean']:.3f} -> {decision}", flush=True)
    return {
        "capability": "1_signal_integration",
        "preregistered_threshold": "K2 accuracy >= 0.85 AND beats P0_AdEx by >= +0.15",
        "passed": passed,
        "decision": decision,
        "delta_k2_minus_p0": float(k2_acc - p0_acc),
        "split": {"train": 80, "val": 40, "test": 80, "seeds": SEEDS_10},
        "conditions": summary,
    }


def _gen_cap2_dataset(rng: np.random.Generator, n_trials: int, T: int = 100, dt_ms: float = 0.5):
    spikes = np.zeros((n_trials, T, 5), dtype=np.float64)
    labels = np.zeros((n_trials,), dtype=np.int64)
    contexts = np.zeros((n_trials,), dtype=np.int64)
    for i in range(n_trials):
        ctx = i % 2
        y_target = (i // 2) % 2
        y_dist = int(rng.integers(0, 2))
        y0 = y_target if ctx == 0 else y_dist
        y1 = y_target if ctx == 1 else y_dist
        labels[i] = y_target
        contexts[i] = ctx
        for tm in np.linspace(8.0, 42.0, 6) + rng.uniform(-2.0, 2.0, size=6):
            spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 3)), y0] += 1.0
        for tm in np.linspace(8.0, 42.0, 6) + rng.uniform(-2.0, 2.0, size=6):
            spikes[i, int(np.clip(round(tm / dt_ms), 2, T - 3)), 2 + y1] += 1.0
        for ch in range(4):
            noise_mask = rng.random(T) < 0.025
            spikes[i, noise_mask, ch] += 1.0
        if ctx == 1:
            spikes[i, :, 4] = 1.0
    perm = rng.permutation(n_trials)
    return spikes[perm], labels[perm], contexts[perm]


def _run_batched_vip_sst_pyr_cap2(
    spikes: np.ndarray, contexts: np.ndarray, modulated: bool, dt_ms: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, float]:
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

    i_sst_base = torch.full((B, 1), 160.0, dtype=torch.float64)
    i_vip0 = torch.zeros((B, 1), dtype=torch.float64)
    i_vip1 = torch.zeros((B, 1), dtype=torch.float64)
    if modulated:
        i_vip0[ctx_t == 0, 0] = 280.0
        i_vip1[ctx_t == 1, 0] = 280.0

    cnt0 = np.zeros((B,), dtype=np.float64)
    cnt1 = np.zeros((B,), dtype=np.float64)
    vsum0 = np.zeros((B,), dtype=np.float64)
    vsum1 = np.zeros((B,), dtype=np.float64)
    att_dep = np.zeros((B,), dtype=np.float64)
    unatt_dep = np.zeros((B,), dtype=np.float64)

    for t in range(T):
        g_ampa_p0.mul_(d_ampa); g_ampa_p1.mul_(d_ampa)
        g_gaba_p0.mul_(d_gaba); g_gaba_p1.mul_(d_gaba)
        g_gaba_s0.mul_(d_gaba); g_gaba_s1.mul_(d_gaba)

        o_v0 = vip0.step(i_ext_pA=i_vip0, dt_ms=dt_ms)
        o_v1 = vip1.step(i_ext_pA=i_vip1, dt_ms=dt_ms)
        g_gaba_s0[:, 0] += o_v0.spikes.to(torch.float64) * 40.0
        g_gaba_s1[:, 0] += o_v1.spikes.to(torch.float64) * 40.0

        o_s0 = sst0.step(i_ext_pA=i_sst_base, g_gaba_a_nS=g_gaba_s0, dt_ms=dt_ms)
        o_s1 = sst1.step(i_ext_pA=i_sst_base, g_gaba_a_nS=g_gaba_s1, dt_ms=dt_ms)

        g_gaba_p0[:, 0] += o_s0.spikes.to(torch.float64) * 28.0
        g_gaba_p1[:, 0] += o_s0.spikes.to(torch.float64) * 28.0
        g_gaba_p0[:, 1] += o_s1.spikes.to(torch.float64) * 28.0
        g_gaba_p1[:, 1] += o_s1.spikes.to(torch.float64) * 28.0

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
    return preds, np.stack([cnt0, cnt1], axis=1), snr_db


def _cap2_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    rng_tr = np.random.default_rng(seed + 1100)
    rng_va = np.random.default_rng(seed + 1200)
    rng_te = np.random.default_rng(seed + 1300)
    sp_tr, y_tr, ctx_tr = _gen_cap2_dataset(rng_tr, 60)
    sp_va, y_va, ctx_va = _gen_cap2_dataset(rng_va, 30)
    sp_te, y_te, ctx_te = _gen_cap2_dataset(rng_te, 60)

    res: Dict[str, Any] = {}
    for cname, modulated, n_edges, n_total in [
        ("UAN_VIP_SST_Pyr_Modulated", True, 10, 10),
        ("UAN_No_Modulation", False, 8, 8),
    ]:
        t0 = time.perf_counter()
        preds_te, _, snr_db = _run_batched_vip_sst_pyr_cap2(sp_te, ctx_te, modulated=modulated)
        preds_va, _, _ = _run_batched_vip_sst_pyr_cap2(sp_va, ctx_va, modulated=modulated)
        wall_s = time.perf_counter() - t0
        res[cname] = {
            "trainable_params": 0,
            "total_params": n_total,
            "directed_edges": n_edges,
            "val_acc": float(np.mean(preds_va == y_va)),
            "test_acc": float(np.mean(preds_te == y_te)),
            "snr_gain_db": snr_db,
            "wall_s": wall_s,
            "device": "cpu (1-thread float64 batched)",
        }

    def _gated_feats(sp, ctx):
        s = sp[:, :, :4].sum(axis=1)
        c0 = (1.0 - ctx)[:, None]
        c1 = ctx[:, None]
        return np.concatenate([s[:, :2] * c0, s[:, 2:] * c1], axis=1)

    res["ParamMatched_GatedLinear_10p"] = train_eval_linear(
        _gated_feats(sp_tr, ctx_tr), y_tr, _gated_feats(sp_te, ctx_te), y_te,
        seed, bias=True, epochs=80, lr=0.06,
    )
    res["Conv_GRU_248p"] = train_eval_gru(sp_tr, y_tr, sp_te, y_te, seed, hidden=6, epochs=40, lr=0.03)
    return seed, res


def run_cap2() -> Dict[str, Any]:
    print("[Cap 2: Selective Processing] Running 10 seeds...", flush=True)
    conds = ["UAN_VIP_SST_Pyr_Modulated", "UAN_No_Modulation", "ParamMatched_GatedLinear_10p", "Conv_GRU_248p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, r in ex.map(_cap2_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
    summary = {}
    for c in conds:
        entry: Dict[str, Any] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "test_acc": summarize([per_seed[c][str(s)]["test_acc"] for s in SEEDS_10]),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
        if "snr_gain_db" in per_seed[c]["101"]:
            entry["snr_gain_db"] = summarize([per_seed[c][str(s)]["snr_gain_db"] for s in SEEDS_10])
        summary[c] = entry
    mod_acc = summary["UAN_VIP_SST_Pyr_Modulated"]["test_acc"]["mean"]
    nomod_acc = summary["UAN_No_Modulation"]["test_acc"]["mean"]
    passed = (mod_acc >= 0.85) and ((mod_acc - nomod_acc) >= 0.10)
    decision = "Retain" if passed else ("Refine" if mod_acc > nomod_acc else "Reject")
    print(f"  [Cap 2] Mod={mod_acc:.3f}, NoMod={nomod_acc:.3f}, GatedLin={summary['ParamMatched_GatedLinear_10p']['test_acc']['mean']:.3f}, GRU={summary['Conv_GRU_248p']['test_acc']['mean']:.3f} -> {decision}", flush=True)
    return {
        "capability": "2_selective_processing",
        "preregistered_threshold": "Accuracy >= 0.85 AND >= +0.10 over unmodulated UAN",
        "passed": passed,
        "decision": decision,
        "delta_mod_minus_nomod": float(mod_acc - nomod_acc),
        "split": {"train": 60, "val": 30, "test": 60, "seeds": SEEDS_10},
        "conditions": summary,
    }


def _gen_cap4_dataset(rng: np.random.Generator, n_trials: int, T_pre: int = 120, T_post: int = 160, dt_ms: float = 0.5):
    T = T_pre + T_post
    spikes = np.zeros((n_trials, T, 2), dtype=np.float64)
    labels = np.zeros((n_trials,), dtype=np.int64)
    for i in range(n_trials):
        y = i % 2
        labels[i] = y
        p_hi_pre, p_lo_pre = 0.10, 0.03
        p_hi_post, p_lo_post = 0.30, 0.12
        for ch in (0, 1):
            p1 = p_hi_pre if ch == y else p_lo_pre
            p2 = p_hi_post if ch == y else p_lo_post
            spikes[i, :T_pre, ch] = (rng.random(T_pre) < p1).astype(np.float64)
            spikes[i, T_pre:, ch] = (rng.random(T_post) < p2).astype(np.float64)
    perm = rng.permutation(n_trials)
    return spikes[perm], labels[perm]


def _run_batched_cap4_uan(spikes: np.ndarray, mode: str, T_pre: int = 120, dt_ms: float = 0.5) -> Dict[str, Any]:
    B, T, _ = spikes.shape
    use_stp = (mode == "UAN_STP_AdEx")
    if mode == "UAN_STP_AdEx":
        cfg = NeuronConfig(
            point_neuron=False, num_dendrites=2, spike_mode="adex",
            c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
            g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
            v_thresh_ais_mV=-48.0, delta_t_ais_mV=2.0, b_ais_pA=45.0, tau_w_ais_ms=100.0, t_ref_ms=2.0,
            g_axial_dend_soma_nS=12.0, g_axial_soma_ais_nS=100.0,
        )
    elif mode == "UAN_Fixed":
        cfg = NeuronConfig(
            point_neuron=False, num_dendrites=2, spike_mode="adex",
            c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
            g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
            v_thresh_ais_mV=-52.0, delta_t_ais_mV=2.0, b_ais_pA=0.0, tau_w_ais_ms=100.0, t_ref_ms=5.0,
            g_axial_dend_soma_nS=12.0, g_axial_soma_ais_nS=100.0,
        )
    else:
        cfg = NeuronConfig(
            point_neuron=True, num_dendrites=0, spike_mode="lif",
            c_soma_pF=50.0, g_leak_soma_nS=4.0, v_thresh_ais_mV=-54.0, v_reset_ais_mV=-70.0, t_ref_ms=5.0,
        )

    solver = SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64")
    n0 = UnifiedNeuronV1(cfg, solver=solver, batch_size=B, device="cpu")
    n1 = UnifiedNeuronV1(cfg, solver=solver, batch_size=B, device="cpu")
    nc = n0.n_comp

    g0 = torch.zeros((B, nc), dtype=torch.float64)
    g1 = torch.zeros((B, nc), dtype=torch.float64)
    x0 = torch.ones((B,), dtype=torch.float64)
    x1 = torch.ones((B,), dtype=torch.float64)
    d_ampa = math.exp(-dt_ms / 5.0)
    d_rec = math.exp(-dt_ms / 120.0)
    u_stp = 0.45
    g_bar = (18.0 / u_stp) if use_stp else 18.0

    sp_t = torch.tensor(spikes, dtype=torch.float64)
    pre_c0 = np.zeros((B,)); pre_c1 = np.zeros((B,))
    post_c0 = np.zeros((B,)); post_c1 = np.zeros((B,))
    post_rates = np.zeros((T - T_pre,), dtype=np.float64)

    for t in range(T):
        g0.mul_(d_ampa); g1.mul_(d_ampa)
        if use_stp:
            x0 = 1.0 - (1.0 - x0) * d_rec
            x1 = 1.0 - (1.0 - x1) * d_rec
            r0 = sp_t[:, t, 0] * (u_stp * x0)
            r1 = sp_t[:, t, 1] * (u_stp * x1)
            x0 = torch.clamp(x0 - r0, 0.05, 1.0)
            x1 = torch.clamp(x1 - r1, 0.05, 1.0)
        else:
            r0 = sp_t[:, t, 0]
            r1 = sp_t[:, t, 1]

        g0[:, 0] += r0 * g_bar
        g1[:, 0] += r1 * g_bar
        o0 = n0.step(g_ampa_nS=g0, dt_ms=dt_ms)
        o1 = n1.step(g_ampa_nS=g1, dt_ms=dt_ms)
        s0 = o0.spikes.detach().numpy().astype(np.float64)
        s1 = o1.spikes.detach().numpy().astype(np.float64)
        if t < T_pre:
            pre_c0 += s0; pre_c1 += s1
        else:
            post_c0 += s0; post_c1 += s1
            post_rates[t - T_pre] = float(np.mean(s0 + s1))

    w = 10
    sm = np.convolve(post_rates, np.ones(w) / w, mode="valid")
    peak_i = int(np.argmax(sm[:30])) if len(sm) >= 30 else 0
    steady = float(np.mean(sm[-30:])) if len(sm) >= 30 else float(sm[-1])
    target_lvl = steady + 0.37 * max(0.0, float(sm[peak_i]) - steady)
    adapt_idx = peak_i
    for k in range(peak_i, len(sm)):
        if sm[k] <= target_lvl:
            adapt_idx = k
            break
    adapt_ms = float(max(0, adapt_idx - peak_i) * dt_ms)

    return {
        "pre_pred": (pre_c1 > pre_c0).astype(np.int64),
        "post_pred": (post_c1 > post_c0).astype(np.int64),
        "adapt_time_ms": adapt_ms,
    }


def _cap4_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    rng_tr = np.random.default_rng(seed + 4100)
    rng_te = np.random.default_rng(seed + 4200)
    T_pre, T_post = 120, 160
    sp_tr, y_tr = _gen_cap4_dataset(rng_tr, 60, T_pre=T_pre, T_post=T_post)
    sp_te, y_te = _gen_cap4_dataset(rng_te, 40, T_pre=T_pre, T_post=T_post)

    res: Dict[str, Any] = {}
    for mode, n_total in [("UAN_STP_AdEx", 8), ("UAN_Fixed", 6), ("P0_LIF", 4)]:
        t0 = time.perf_counter()
        out = _run_batched_cap4_uan(sp_te, mode, T_pre=T_pre)
        wall_s = time.perf_counter() - t0
        res[mode] = {
            "trainable_params": 0,
            "total_params": n_total,
            "directed_edges": 2,
            "pre_shift_acc": float(np.mean(out["pre_pred"] == y_te)),
            "post_shift_acc": float(np.mean(out["post_pred"] == y_te)),
            "test_acc": float(np.mean(out["post_pred"] == y_te)),
            "adaptation_time_ms": out["adapt_time_ms"],
            "wall_s": wall_s,
            "device": "cpu (1-thread float64 batched)",
        }

    X_tr_pre = sp_tr[:, :T_pre, :].mean(axis=1)
    X_te_pre = sp_te[:, :T_pre, :].mean(axis=1)
    X_te_post = sp_te[:, T_pre:, :].mean(axis=1)
    pm = train_eval_mlp(X_tr_pre, y_tr, X_te_post, y_te, seed, hidden=1, epochs=100, lr=0.05, extra_evals={"pre_shift_acc": (X_te_pre, y_te)})
    pm["pre_shift_acc"] = pm["extra_evals"]["pre_shift_acc"]
    pm["post_shift_acc"] = pm["test_acc"]
    res["ParamMatched_MLP_7p"] = pm

    gru = train_eval_gru(
        sp_tr[:, :T_pre, :], y_tr, sp_te[:, T_pre:, :], y_te, seed, hidden=6, epochs=30, lr=0.03,
        extra_evals={"pre_shift_acc": (sp_te[:, :T_pre, :], y_te)},
    )
    gru["pre_shift_acc"] = gru["extra_evals"]["pre_shift_acc"]
    gru["post_shift_acc"] = gru["test_acc"]
    res["Conv_GRU_194p"] = gru
    return seed, res


def run_cap4() -> Dict[str, Any]:
    print("[Cap 4: Adaptation] Running 10 seeds...", flush=True)
    conds = ["UAN_STP_AdEx", "UAN_Fixed", "P0_LIF", "ParamMatched_MLP_7p", "Conv_GRU_194p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, r in ex.map(_cap4_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
    summary = {}
    for c in conds:
        entry: Dict[str, Any] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "pre_shift_acc": summarize([per_seed[c][str(s)]["pre_shift_acc"] for s in SEEDS_10]),
            "post_shift_acc": summarize([per_seed[c][str(s)]["post_shift_acc"] for s in SEEDS_10]),
            "test_acc": summarize([per_seed[c][str(s)]["post_shift_acc"] for s in SEEDS_10]),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
        if "adaptation_time_ms" in per_seed[c]["101"]:
            entry["adaptation_time_ms"] = summarize([per_seed[c][str(s)]["adaptation_time_ms"] for s in SEEDS_10])
        summary[c] = entry
    stp_post = summary["UAN_STP_AdEx"]["post_shift_acc"]["mean"]
    lif_post = summary["P0_LIF"]["post_shift_acc"]["mean"]
    fix_post = summary["UAN_Fixed"]["post_shift_acc"]["mean"]
    best_null = max(lif_post, fix_post)
    passed = (stp_post >= 0.80) and ((stp_post - best_null) >= 0.10)
    decision = "Retain" if passed else ("Refine" if stp_post > best_null else "Reject")
    print(f"  [Cap 4] STP_AdEx={stp_post:.3f}, Fixed={fix_post:.3f}, P0_LIF={lif_post:.3f}, PM_MLP={summary['ParamMatched_MLP_7p']['post_shift_acc']['mean']:.3f}, GRU={summary['Conv_GRU_194p']['post_shift_acc']['mean']:.3f} -> {decision}", flush=True)
    return {
        "capability": "4_adaptation",
        "preregistered_threshold": "Post-shift accuracy >= 0.80 AND >= +0.10 over P0_LIF/UAN_Fixed",
        "passed": passed,
        "decision": decision,
        "delta_over_best_null": float(stp_post - best_null),
        "split": {"train": 60, "pre_shift_test": 40, "post_shift_test": 40, "seeds": SEEDS_10},
        "conditions": summary,
    }


def run_runtime_benchmark() -> Dict[str, Any]:
    print("[Runtime] Running same-device CPU-vs-CPU and GPU-vs-GPU benchmarks...", flush=True)
    B, T = 256, 100
    out: Dict[str, Any] = {
        "workload": {"batch_size": B, "steps": T, "total_neuron_steps": B * T},
        "energy_measurement_policy": "CPU power is unmeasured; GPU board power (nvidia-smi) is reported ONLY for GPU-vs-GPU comparisons and never compared against CPU.",
        "cpu": {},
        "cuda": {},
    }
    cfg = NeuronConfig(point_neuron=False, num_dendrites=2, spike_mode="adex")
    for dt_str, td in [("float64", torch.float64), ("float32", torch.float32)]:
        torch.set_num_threads(4)
        neuron = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dt_str), batch_size=B, device="cpu")
        g = torch.full((B, 4), 2.5, dtype=td)
        for _ in range(5):
            neuron.step(g_ampa_nS=g, dt_ms=0.5)
        t0 = time.perf_counter()
        for _ in range(T):
            neuron.step(g_ampa_nS=g, dt_ms=0.5)
        wall_s = time.perf_counter() - t0
        out["cpu"][f"UAN_K2_batched_{dt_str}"] = {
            "wall_s": wall_s,
            "neuron_steps_per_s": float((B * T) / wall_s),
            "threads": 4,
            "rss_mb": float(psutil.Process().memory_info().rss / 1e6),
            "energy_j": None,
        }

    torch.set_num_threads(4)
    gru = nn.GRU(4, 6, batch_first=True)
    x_cpu = torch.randn(B, T, 4)
    with torch.no_grad():
        gru(x_cpu)
        t0 = time.perf_counter()
        gru(x_cpu)
        wall_s = time.perf_counter() - t0
    out["cpu"]["Conv_GRU_batched_float32"] = {
        "wall_s": wall_s,
        "trials_per_s": float(B / wall_s),
        "threads": 4,
        "energy_j": None,
    }

    if torch.cuda.is_available():
        for dt_str, td in [("float64", torch.float64), ("float32", torch.float32)]:
            torch.cuda.reset_peak_memory_stats()
            neuron = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dt_str), batch_size=B, device="cuda")
            g = torch.full((B, 4), 2.5, dtype=td, device="cuda")
            for _ in range(5):
                neuron.step(g_ampa_nS=g, dt_ms=0.5)
            torch.cuda.synchronize()
            p0 = sample_gpu_power_w()
            t0 = time.perf_counter()
            for _ in range(T):
                neuron.step(g_ampa_nS=g, dt_ms=0.5)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            p1 = sample_gpu_power_w()
            pw = 0.5 * (p0 + p1) if (p0 is not None and p1 is not None) else (p0 or p1)
            out["cuda"][f"UAN_K2_batched_{dt_str}"] = {
                "wall_s": wall_s,
                "neuron_steps_per_s": float((B * T) / wall_s),
                "peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1e6),
                "gpu_power_w": pw,
                "gpu_energy_j": float(pw * wall_s) if pw is not None else None,
            }
        torch.cuda.reset_peak_memory_stats()
        gru_g = nn.GRU(4, 6, batch_first=True).cuda()
        x_g = torch.randn(B, T, 4, device="cuda")
        with torch.no_grad():
            gru_g(x_g)
            torch.cuda.synchronize()
            p0 = sample_gpu_power_w()
            t0 = time.perf_counter()
            gru_g(x_g)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            p1 = sample_gpu_power_w()
        pw = 0.5 * (p0 + p1) if (p0 is not None and p1 is not None) else (p0 or p1)
        out["cuda"]["Conv_GRU_batched_float32"] = {
            "wall_s": wall_s,
            "trials_per_s": float(B / wall_s),
            "peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1e6),
            "gpu_power_w": pw,
            "gpu_energy_j": float(pw * wall_s) if pw is not None else None,
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="1,2,4,rt")
    args = ap.parse_args()
    selected = set(args.caps.split(","))
    out_dir = REPO_ROOT / "docs" / "validation"
    results: Dict[str, Any] = {}
    if "1" in selected:
        results["1_signal_integration"] = run_cap1()
    if "2" in selected:
        results["2_selective_processing"] = run_cap2()
    if "4" in selected:
        results["4_adaptation"] = run_cap4()
    if "rt" in selected:
        results["runtime_benchmark"] = run_runtime_benchmark()
    (out_dir / "V0_7_0_CAPS_1_2_4_RT.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("PART1_DONE", flush=True)
