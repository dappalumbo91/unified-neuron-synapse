"""v0.7.0 Seven-Capability Benchmark Campaign (Part 2: Caps 3, 5, 6, 7).

Executes Capabilities 3 (Temporal Learning), 5 (Associative Learning),
6 (Generalization), and 7 (Stability) strictly per:
  docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md

Uses real MicrocircuitNetworkV1 + DynamicSynapseV1 + ThreeFactorSTDP on CPU
(1 thread per worker, 4 parallel workers across the 10 seeds [101..110]).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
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

from unified_neuron_synapse.config import (  # noqa: E402
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)
from unified_neuron_synapse.network.microcircuit import DirectedEdge, MicrocircuitNetworkV1  # noqa: E402

SEEDS_10 = list(range(101, 111))


def summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_k2_v061_profile() -> Dict[str, Any]:
    p = REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_k2_calibrated_v0.6.1.json"
    return json.loads(p.read_text(encoding="utf-8"))


# =============================================================================
# REAL UAN MICROCIRCUIT CLASSIFIER (reusing v0.6.1 MicrocircuitNetworkV1)
# =============================================================================

class UANMicrocircuitClassifier:
    def __init__(
        self,
        n_in: int,
        condition: str,
        seed: int,
        dt_ms: float = 0.5,
        sequence_mode: bool = False,
        eta: float = 0.22,
        tau_e_ms: float = 120.0,
        homeostasis: bool = False,
        use_k2_v061_profile: bool = False,
    ) -> None:
        self.n_in = n_in
        self.condition = condition
        self.dt_ms = dt_ms
        self.sequence_mode = sequence_mode
        self.homeostasis = homeostasis
        rng = np.random.default_rng(seed)

        in_cfg = NeuronConfig(
            point_neuron=True, num_dendrites=0, spike_mode="lif",
            c_soma_pF=20.0, g_leak_soma_nS=4.0,
            v_thresh_ais_mV=-50.0, v_reset_ais_mV=-71.0, t_ref_ms=1.5,
        )
        if use_k2_v061_profile:
            hp = load_k2_v061_profile()["selected_k2_v061_hyperparameters"]
            out_cfg = NeuronConfig(
                point_neuron=False, num_dendrites=2, spike_mode="adex",
                c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
                g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
                g_axial_dend_soma_nS=float(hp["g_ds"]),
                g_axial_soma_ais_nS=float(hp["g_sa"]),
                v_thresh_ais_mV=-44.0 + float(hp["v_thresh_offset"]),
                delta_t_ais_mV=float(hp["delta_t"]),
                a_ais_nS=float(hp["a_ais"]),
                b_ais_pA=float(hp["b_ais"]),
                tau_w_ais_ms=float(hp["tau_w"]),
                t_ref_ms=float(hp["t_ref"]),
            )
        else:
            out_cfg = NeuronConfig(
                point_neuron=False, num_dendrites=2, spike_mode="adex",
                c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
                g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
                v_thresh_ais_mV=-44.0, delta_t_ais_mV=2.0,
                b_ais_pA=20.0, tau_w_ais_ms=80.0, t_ref_ms=2.0,
            )

        neuron_configs = [in_cfg] * n_in + [out_cfg, out_cfg]
        use_stp = condition in ("UAN_STP_Only", "UAN_ThreeFactor_STDP", "UAN_ThreeFactor_STDP_Homeostatic", "UAN_Full_Compartmental")
        use_stdp = condition in ("UAN_ThreeFactor_STDP", "UAN_ThreeFactor_STDP_Homeostatic", "UAN_Full_Compartmental")

        edges: List[DirectedEdge] = []
        self.edge_post_out: List[int] = []
        delays = [1.0, 19.0] if sequence_mode else [1.0]
        g_bar = 65.0 if sequence_mode else 55.0

        for pre_id in range(n_in):
            for d_idx, d_ms in enumerate(delays):
                for out_idx in (0, 1):
                    post_id = n_in + out_idx
                    w0 = float(rng.uniform(0.55, 0.70))
                    syn_cfg = SynapseConfig(
                        receptor="AMPA", g_bar_nS=g_bar, delay_ms=d_ms,
                        u_baseline=0.35 if use_stp else 1.0,
                        tau_d_ms=150.0 if use_stp else 0.05,
                        tau_f_ms=100.0 if use_stp else 0.05,
                        facilitation_enabled=use_stp,
                        tau_decay_ms=6.0, w_init=w0,
                    )
                    plast_cfg = (
                        PlasticityConfig(
                            enabled=True, tau_pre_ms=20.0, tau_post_ms=20.0,
                            tau_e_ms=tau_e_ms, a_plus=1.0, a_minus=0.5,
                            eta=eta, w_min=0.05, w_max=2.0,
                        )
                        if use_stdp else None
                    )
                    target_comp = "dend_0" if (d_idx == 0 and pre_id % 2 == 0) else "dend_1"
                    edges.append(
                        DirectedEdge(
                            pre_id=pre_id, post_id=post_id,
                            target_compartment=target_comp,
                            synapse_config=syn_cfg, plasticity_config=plast_cfg,
                        )
                    )
                    self.edge_post_out.append(out_idx)

        self.net = MicrocircuitNetworkV1(
            neuron_configs=neuron_configs, edges=edges,
            solver=SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64"),
            modulation=ModulationConfig(), device="cpu",
        )
        self.use_stdp = use_stdp
        self.directed_edges = len(edges)
        self.trainable_params = (len(edges) + (2 if homeostasis else 0)) if use_stdp else 0
        self.total_params = len(edges) + (2 if homeostasis else 0)
        # Homeostatic intrinsic threshold offsets per output neuron (mV)
        self.v_thresh_base = [float(self.net.neurons[n_in + oi].cfg.v_thresh_ais_mV) for oi in (0, 1)]
        self.v_thresh_curr = list(self.v_thresh_base)

    def reset_trial_state(self) -> None:
        saved_w = [s.w.clone() for s in self.net.synapses]
        self.net.reset_state()
        for s, w in zip(self.net.synapses, saved_w):
            s.set_weights(w)

    def run_trial(self, spike_train: np.ndarray, target_y: int | None = None, learn: bool = False) -> Tuple[int, List[int]]:
        self.reset_trial_state()
        T = spike_train.shape[0]
        out_counts = [0, 0]
        out_v_max = [-1e9, -1e9]

        for t in range(T):
            i_ext_map = {}
            for ch in range(self.n_in):
                if spike_train[t, ch] > 0.5:
                    cur = torch.zeros((1, 1), dtype=torch.float64)
                    cur[0, 0] = 2500.0
                    i_ext_map[ch] = cur
            outs = self.net.step(i_ext_by_neuron=i_ext_map, modulator_delta=0.0, dt_ms=self.dt_ms)
            for oi in (0, 1):
                o = outs[self.n_in + oi]
                if bool(o.spikes[0].item()):
                    out_counts[oi] += 1
                v_soma = float(o.v_mV[0, self.net.neurons[self.n_in + oi].soma_idx].item())
                if v_soma > out_v_max[oi]:
                    out_v_max[oi] = v_soma

        if out_counts[0] != out_counts[1]:
            pred = 0 if out_counts[0] > out_counts[1] else 1
        else:
            pred = 0 if out_v_max[0] >= out_v_max[1] else 1

        if learn and target_y is not None and self.use_stdp:
            for ei, out_idx in enumerate(self.edge_post_out):
                plast = self.net.plasticity[ei]
                if plast is None:
                    continue
                if out_idx == target_y:
                    delta = 1.0 if pred != target_y else 0.25
                else:
                    delta = -1.0 if (out_counts[out_idx] > 0 or pred != target_y) else -0.15
                new_w = plast.apply_modulator(self.net.synapses[ei].w, delta)
                self.net.synapses[ei].set_weights(new_w)

            # Intrinsic excitability homeostasis (only when enabled)
            if self.homeostasis:
                for oi in (0, 1):
                    if out_counts[oi] == 0:
                        self.v_thresh_curr[oi] = max(-54.0, self.v_thresh_curr[oi] - 0.8)
                    elif out_counts[oi] > 3:
                        self.v_thresh_curr[oi] = min(-40.0, self.v_thresh_curr[oi] + 0.3)
                    self.net.neurons[self.n_in + oi].cfg = replace(self.net.neurons[self.n_in + oi].cfg, v_thresh_ais_mV=self.v_thresh_curr[oi])

        return pred, out_counts


# =============================================================================
# SHARED BASELINES
# =============================================================================

def _seq_features_4(trials: List[Tuple[np.ndarray, int]]) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for sp, y in trials:
        T = sp.shape[0]
        h = T // 2
        xs.append([sp[:h, 0].sum(), sp[h:, 0].sum(), sp[:h, 1].sum(), sp[h:, 1].sum()])
        ys.append(y)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _count_features_4(trials: List[Tuple[np.ndarray, int]]) -> Tuple[np.ndarray, np.ndarray]:
    xs = [sp.sum(axis=0) for sp, _ in trials]
    ys = [y for _, y in trials]
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _run_linear_baseline(
    tr, te, seed: int, feat_fn, extra_sets: Dict[str, Any] | None = None,
    epochs: int = 50, lr: float = 0.08,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    X_tr, y_tr = feat_fn(tr)
    X_te, y_te = feat_fn(te)
    model = nn.Linear(X_tr.shape[1], 2, bias=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    for _ in range(epochs):
        opt.zero_grad(); loss_fn(model(xt), yt).backward(); opt.step()
    with torch.no_grad():
        acc = float((model(torch.tensor(X_te)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_sets:
            for k, ds in extra_sets.items():
                xe, ye = feat_fn(ds)
                extras[k] = float((model(torch.tensor(xe)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
    return {
        "trainable_params": count_params(model), "total_params": count_params(model),
        "directed_edges": X_tr.shape[1] * 2, "test_acc": acc, "extra_evals": extras,
        "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float32)",
    }


def _run_mlp_baseline(
    tr, te, seed: int, feat_fn, hidden: int = 18, extra_sets: Dict[str, Any] | None = None,
    epochs: int = 60, lr: float = 0.03,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    X_tr, y_tr = feat_fn(tr)
    X_te, y_te = feat_fn(te)
    model = nn.Sequential(nn.Linear(X_tr.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 2))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    for _ in range(epochs):
        opt.zero_grad(); loss_fn(model(xt), yt).backward(); opt.step()
    with torch.no_grad():
        acc = float((model(torch.tensor(X_te)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_sets:
            for k, ds in extra_sets.items():
                xe, ye = feat_fn(ds)
                extras[k] = float((model(torch.tensor(xe)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
    return {
        "trainable_params": count_params(model), "total_params": count_params(model),
        "directed_edges": X_tr.shape[1] * hidden + hidden * 2, "test_acc": acc, "extra_evals": extras,
        "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float32)",
    }


def _run_gru_baseline(
    tr, te, seed: int, hidden: int = 6, extra_sets: Dict[str, Any] | None = None,
    epochs: int = 35, lr: float = 0.03,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    X_tr = np.stack([sp for sp, _ in tr], axis=0).astype(np.float32)
    y_tr = np.asarray([y for _, y in tr], dtype=np.int64)
    X_te = np.stack([sp for sp, _ in te], axis=0).astype(np.float32)
    y_te = np.asarray([y for _, y in te], dtype=np.int64)
    in_dim = X_tr.shape[2]

    class GRUClf(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(in_dim, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, 2)
        def forward(self, x):
            _, h = self.gru(x)
            return self.fc(h[-1])

    model = GRUClf()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    for _ in range(epochs):
        opt.zero_grad(); loss_fn(model(xt), yt).backward(); opt.step()
    with torch.no_grad():
        acc = float((model(torch.tensor(X_te)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_sets:
            for k, ds in extra_sets.items():
                xe = np.stack([sp for sp, _ in ds], axis=0).astype(np.float32)
                ye = np.asarray([y for _, y in ds], dtype=np.int64)
                extras[k] = float((model(torch.tensor(xe)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())
    return {
        "trainable_params": count_params(model), "total_params": count_params(model),
        "directed_edges": in_dim * hidden + hidden * hidden + hidden * 2,
        "test_acc": acc, "extra_evals": extras,
        "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float32)",
    }


# =============================================================================
# CAPABILITY 3: TEMPORAL LEARNING (80 tr / 40 val / 80 test + shifted-onset OOD)
# =============================================================================

def _gen_seq_trials(rng: np.random.Generator, n_trials: int, shifted: bool = False, duration_ms: float = 55.0, dt_ms: float = 0.5):
    T = int(round(duration_ms / dt_ms))
    trials = []
    for i in range(n_trials):
        y = i % 2
        sp = np.zeros((T, 2), dtype=np.float32)
        onset = float(rng.uniform(-2.0, 3.0)) if shifted else 0.0
        isi = float(rng.uniform(16.0, 22.0))
        t1 = np.array([6.0, 10.0, 14.0]) + onset + rng.uniform(-1.0, 1.0, size=3)
        t2 = t1 + isi + rng.uniform(-1.0, 1.0, size=3)
        first_ch, second_ch = (0, 1) if y == 0 else (1, 0)
        for tm in t1:
            sp[int(np.clip(round(tm / dt_ms), 1, T - 2)), first_ch] = 1.0
        for tm in t2:
            sp[int(np.clip(round(tm / dt_ms), 1, T - 2)), second_ch] = 1.0
        trials.append((sp, y))
    rng.shuffle(trials)
    return trials


def _cap3_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    tr = _gen_seq_trials(np.random.default_rng(seed + 3100), 80, shifted=False)
    va = _gen_seq_trials(np.random.default_rng(seed + 3200), 40, shifted=False)
    te = _gen_seq_trials(np.random.default_rng(seed + 3300), 80, shifted=False)
    te_ood = _gen_seq_trials(np.random.default_rng(seed + 3400), 80, shifted=True)

    res: Dict[str, Any] = {}
    for cond, homeo in [
        ("UAN_Fixed", False),
        ("UAN_STP_Only", False),
        ("UAN_ThreeFactor_STDP", False),
        ("UAN_ThreeFactor_STDP_Homeostatic", True),
    ]:
        t0 = time.perf_counter()
        clf = UANMicrocircuitClassifier(
            n_in=2, condition=cond, seed=seed, dt_ms=0.5,
            sequence_mode=True, eta=0.22, tau_e_ms=120.0, homeostasis=homeo,
        )
        if clf.use_stdp:
            for sp, y in tr:
                clf.run_trial(sp, target_y=y, learn=True)
        val_acc = sum(1 for sp, y in va if clf.run_trial(sp, learn=False)[0] == y) / len(va)
        test_acc = sum(1 for sp, y in te if clf.run_trial(sp, learn=False)[0] == y) / len(te)
        ood_acc = sum(1 for sp, y in te_ood if clf.run_trial(sp, learn=False)[0] == y) / len(te_ood)
        res[cond] = {
            "trainable_params": clf.trainable_params,
            "total_params": clf.total_params,
            "directed_edges": clf.directed_edges,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "shifted_ood_acc": ood_acc,
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (1-thread float64)",
        }

    lin = _run_linear_baseline(tr, te, seed, _seq_features_4, extra_sets={"shifted_ood_acc": te_ood})
    lin["shifted_ood_acc"] = lin["extra_evals"]["shifted_ood_acc"]
    res["ParamMatched_Linear_8p"] = lin

    gru = _run_gru_baseline(tr, te, seed, hidden=6, extra_sets={"shifted_ood_acc": te_ood})
    gru["shifted_ood_acc"] = gru["extra_evals"]["shifted_ood_acc"]
    res["Conv_GRU_194p"] = gru
    return seed, res


def run_cap3() -> Dict[str, Any]:
    print("[Cap 3: Temporal Learning] Running 10 seeds (workers=4)...", flush=True)
    conds = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "UAN_ThreeFactor_STDP_Homeostatic", "ParamMatched_Linear_8p", "Conv_GRU_194p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for s, r in ex.map(_cap3_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
            print(f"  [Cap 3] seed {s}: STDP={r['UAN_ThreeFactor_STDP']['test_acc']:.2f}/{r['UAN_ThreeFactor_STDP']['shifted_ood_acc']:.2f}, Homeo={r['UAN_ThreeFactor_STDP_Homeostatic']['test_acc']:.2f}/{r['UAN_ThreeFactor_STDP_Homeostatic']['shifted_ood_acc']:.2f}", flush=True)
    summary = {}
    for c in conds:
        accs = [per_seed[c][str(s)]["test_acc"] for s in SEEDS_10]
        oods = [per_seed[c][str(s)]["shifted_ood_acc"] for s in SEEDS_10]
        summary[c] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "test_acc": summarize(accs),
            "shifted_ood_acc": summarize(oods),
            "seeds_gt_075_id": int(sum(1 for a in accs if a > 0.75)),
            "seeds_gt_075_ood": int(sum(1 for a in oods if a > 0.75)),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
    best_uan_name = max(["UAN_ThreeFactor_STDP", "UAN_ThreeFactor_STDP_Homeostatic"], key=lambda k: summary[k]["shifted_ood_acc"]["mean"])
    best_uan = summary[best_uan_name]
    passed = (
        best_uan["test_acc"]["mean"] >= 0.85
        and best_uan["shifted_ood_acc"]["mean"] >= 0.85
        and best_uan["seeds_gt_075_id"] >= 8
        and best_uan["seeds_gt_075_ood"] >= 8
    )
    decision = "Retain" if passed else ("Refine" if best_uan["test_acc"]["mean"] > 0.55 else "Reject")
    print(f"  [Cap 3] Best UAN ({best_uan_name}): ID={best_uan['test_acc']['mean']:.3f}, OOD={best_uan['shifted_ood_acc']['mean']:.3f} -> {decision}", flush=True)
    return {
        "capability": "3_temporal_learning",
        "preregistered_threshold": "Mean accuracy >= 0.85 across 10 seeds (>= 8/10 seeds > 0.75)",
        "best_uan_variant": best_uan_name,
        "passed": passed,
        "decision": decision,
        "split": {"train": 80, "val": 40, "test": 80, "shifted_ood_test": 80, "seeds": SEEDS_10},
        "conditions": summary,
    }


# =============================================================================
# CAPABILITY 5: ASSOCIATIVE LEARNING (25 ms, 50 ms, 100 ms silent gaps)
# =============================================================================

def _gen_delayed_assoc_trials(rng: np.random.Generator, n_trials: int, gap_ms: float, dt_ms: float = 0.5, noise_p: float = 0.03):
    cue_end_ms = 25.0
    duration_ms = cue_end_ms + gap_ms
    T = int(round(duration_ms / dt_ms))
    cue_steps = int(round(cue_end_ms / dt_ms))
    trials = []
    for i in range(n_trials):
        y = i % 2
        sp = np.zeros((T, 4), dtype=np.float32)
        active = (0, 1) if y == 0 else (2, 3)
        for ch in range(4):
            if ch in active:
                for tm in np.linspace(5.0, cue_end_ms - 3.0, 4) + rng.uniform(-1.5, 1.5, size=4):
                    sp[int(np.clip(round(tm / dt_ms), 1, cue_steps - 1)), ch] = 1.0
            else:
                mask = rng.random(cue_steps - 2) < noise_p
                sp[2:cue_steps, ch] = mask.astype(np.float32)
        trials.append((sp, y))
    rng.shuffle(trials)
    return trials


def _cap5_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    gaps = [25, 50, 100]
    res: Dict[str, Any] = {c: {"by_gap_ms": {}} for c in ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "ParamMatched_Linear_8p", "Conv_GRU_230p"]}

    for g_ms in gaps:
        tr = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5100 + g_ms), 60, gap_ms=float(g_ms))
        va = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5200 + g_ms), 30, gap_ms=float(g_ms))
        te = _gen_delayed_assoc_trials(np.random.default_rng(seed + 5300 + g_ms), 60, gap_ms=float(g_ms))

        for cond in ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP"]:
            t0 = time.perf_counter()
            clf = UANMicrocircuitClassifier(n_in=4, condition=cond, seed=seed, dt_ms=0.5, sequence_mode=False, eta=0.22, tau_e_ms=120.0)
            if clf.use_stdp:
                for sp, y in tr:
                    clf.run_trial(sp, target_y=y, learn=True)
            val_acc = sum(1 for sp, y in va if clf.run_trial(sp, learn=False)[0] == y) / len(va)
            test_acc = sum(1 for sp, y in te if clf.run_trial(sp, learn=False)[0] == y) / len(te)
            res[cond]["by_gap_ms"][str(g_ms)] = {
                "trainable_params": clf.trainable_params, "total_params": clf.total_params,
                "directed_edges": clf.directed_edges, "val_acc": val_acc, "test_acc": test_acc,
                "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float64)",
            }

        res["ParamMatched_Linear_8p"]["by_gap_ms"][str(g_ms)] = _run_linear_baseline(tr, te, seed, _count_features_4)
        res["Conv_GRU_230p"]["by_gap_ms"][str(g_ms)] = _run_gru_baseline(tr, te, seed, hidden=6)

    return seed, res


def run_cap5() -> Dict[str, Any]:
    print("[Cap 5: Associative Learning] Running 10 seeds x 3 gaps (workers=4)...", flush=True)
    conds = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "ParamMatched_Linear_8p", "Conv_GRU_230p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for s, r in ex.map(_cap5_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
            g50 = r["UAN_ThreeFactor_STDP"]["by_gap_ms"]["50"]["test_acc"]
            g100 = r["UAN_ThreeFactor_STDP"]["by_gap_ms"]["100"]["test_acc"]
            print(f"  [Cap 5] seed {s}: STDP 50ms={g50:.2f}, 100ms={g100:.2f}", flush=True)
    summary = {}
    for c in conds:
        gap_sum = {}
        wall_tot = 0.0
        for g in ["25", "50", "100"]:
            gap_sum[g] = summarize([per_seed[c][str(s)]["by_gap_ms"][g]["test_acc"] for s in SEEDS_10])
            wall_tot += sum(per_seed[c][str(s)]["by_gap_ms"][g]["wall_s"] for s in SEEDS_10)
        ex0 = per_seed[c]["101"]["by_gap_ms"]["50"]
        summary[c] = {
            "trainable_params": ex0["trainable_params"],
            "total_params": ex0["total_params"],
            "directed_edges": ex0["directed_edges"],
            "acc_25ms": gap_sum["25"],
            "acc_50ms": gap_sum["50"],
            "acc_100ms": gap_sum["100"],
            "total_wall_s_10seeds": float(wall_tot),
            "device": ex0["device"],
            "per_seed": per_seed[c],
        }
    a50 = summary["UAN_ThreeFactor_STDP"]["acc_50ms"]["mean"]
    a100 = summary["UAN_ThreeFactor_STDP"]["acc_100ms"]["mean"]
    passed = (a50 >= 0.85) and (a100 >= 0.75)
    decision = "Retain" if passed else ("Refine" if (a50 > 0.65 or a100 > 0.65) else "Reject")
    print(f"  [Cap 5] STDP 25ms={summary['UAN_ThreeFactor_STDP']['acc_25ms']['mean']:.3f}, 50ms={a50:.3f}, 100ms={a100:.3f} -> {decision}", flush=True)
    return {
        "capability": "5_associative_learning",
        "preregistered_threshold": "Mean accuracy >= 0.85 at 50 ms AND >= 0.75 at 100 ms",
        "passed": passed,
        "decision": decision,
        "split": {"train": 60, "val": 30, "test": 60, "gaps_ms": [25, 50, 100], "seeds": SEEDS_10},
        "conditions": summary,
    }


# =============================================================================
# CAPABILITY 6: GENERALIZATION (clean train -> 3 OOD regimes without retraining)
# =============================================================================

def _gen_gen_trials(
    rng: np.random.Generator, n_trials: int, regime: str = "clean",
    duration_ms: float = 40.0, dt_ms: float = 0.5,
):
    T = int(round(duration_ms / dt_ms))
    cue_steps = int(round(25.0 / dt_ms))
    trials = []
    for i in range(n_trials):
        y = i % 2
        sp = np.zeros((T, 4), dtype=np.float32)
        active = (0, 1) if y == 0 else (2, 3)
        n_sp = 6 if regime == "rate_scale_1_5x" else 4
        jit = 4.0 if regime == "jitter_4ms" else 1.2
        drop_p = 0.30 if regime == "dropout_30pct" else 0.0
        noise_p = 0.05 if regime == "rate_scale_1_5x" else 0.03
        for ch in range(4):
            if ch in active:
                for tm in np.linspace(5.0, 22.0, n_sp) + rng.uniform(-jit, jit, size=n_sp):
                    if rng.random() >= drop_p:
                        sp[int(np.clip(round(tm / dt_ms), 1, T - 2)), ch] = 1.0
            else:
                mask = rng.random(cue_steps - 2) < noise_p
                sp[2:cue_steps, ch] = mask.astype(np.float32)
        trials.append((sp, y))
    rng.shuffle(trials)
    return trials


def _cap6_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    tr = _gen_gen_trials(np.random.default_rng(seed + 6100), 80, "clean")
    va = _gen_gen_trials(np.random.default_rng(seed + 6200), 40, "clean")
    te_id = _gen_gen_trials(np.random.default_rng(seed + 6300), 60, "clean")
    te_jit = _gen_gen_trials(np.random.default_rng(seed + 6400), 60, "jitter_4ms")
    te_drop = _gen_gen_trials(np.random.default_rng(seed + 6500), 60, "dropout_30pct")
    te_rate = _gen_gen_trials(np.random.default_rng(seed + 6600), 60, "rate_scale_1_5x")
    ood_map = {"jitter_4ms": te_jit, "dropout_30pct": te_drop, "rate_scale_1_5x": te_rate}

    res: Dict[str, Any] = {}
    for cond, use_k2 in [("UAN_ThreeFactor_STDP", False), ("UAN_Full_Compartmental", True)]:
        t0 = time.perf_counter()
        clf = UANMicrocircuitClassifier(
            n_in=4, condition=cond, seed=seed, dt_ms=0.5,
            sequence_mode=False, eta=0.22, tau_e_ms=120.0, use_k2_v061_profile=use_k2,
        )
        for sp, y in tr:
            clf.run_trial(sp, target_y=y, learn=True)
        id_acc = sum(1 for sp, y in te_id if clf.run_trial(sp, learn=False)[0] == y) / len(te_id)
        ood_accs = {k: sum(1 for sp, y in ds if clf.run_trial(sp, learn=False)[0] == y) / len(ds) for k, ds in ood_map.items()}
        mean_ood = float(np.mean(list(ood_accs.values())))
        res[cond] = {
            "trainable_params": clf.trainable_params, "total_params": clf.total_params,
            "directed_edges": clf.directed_edges,
            "id_acc": id_acc, "ood_by_regime": ood_accs,
            "mean_ood_acc": mean_ood, "degradation_gap": float(id_acc - mean_ood),
            "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float64)",
        }

    for name, fn in [
        ("ParamMatched_Linear_8p", lambda: _run_linear_baseline(tr, te_id, seed, _count_features_4, extra_sets=ood_map)),
        ("Conv_MLP_130p", lambda: _run_mlp_baseline(tr, te_id, seed, _count_features_4, hidden=18, extra_sets=ood_map)),
        ("Conv_GRU_230p", lambda: _run_gru_baseline(tr, te_id, seed, hidden=6, extra_sets=ood_map)),
    ]:
        r = fn()
        ood_accs = r["extra_evals"]
        mean_ood = float(np.mean(list(ood_accs.values())))
        res[name] = {
            "trainable_params": r["trainable_params"], "total_params": r["total_params"],
            "directed_edges": r["directed_edges"],
            "id_acc": r["test_acc"], "ood_by_regime": ood_accs,
            "mean_ood_acc": mean_ood, "degradation_gap": float(r["test_acc"] - mean_ood),
            "wall_s": r["wall_s"], "device": r["device"],
        }
    return seed, res


def run_cap6() -> Dict[str, Any]:
    print("[Cap 6: Generalization] Running 10 seeds (workers=4)...", flush=True)
    conds = ["UAN_ThreeFactor_STDP", "UAN_Full_Compartmental", "ParamMatched_Linear_8p", "Conv_MLP_130p", "Conv_GRU_230p"]
    per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in conds}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for s, r in ex.map(_cap6_one_seed, SEEDS_10):
            for c in conds:
                per_seed[c][str(s)] = r[c]
            print(f"  [Cap 6] seed {s}: STDP OOD={r['UAN_ThreeFactor_STDP']['mean_ood_acc']:.2f}, FullK2 OOD={r['UAN_Full_Compartmental']['mean_ood_acc']:.2f}", flush=True)
    summary = {}
    for c in conds:
        summary[c] = {
            "trainable_params": per_seed[c]["101"]["trainable_params"],
            "total_params": per_seed[c]["101"]["total_params"],
            "directed_edges": per_seed[c]["101"]["directed_edges"],
            "id_acc": summarize([per_seed[c][str(s)]["id_acc"] for s in SEEDS_10]),
            "mean_ood_acc": summarize([per_seed[c][str(s)]["mean_ood_acc"] for s in SEEDS_10]),
            "degradation_gap": summarize([per_seed[c][str(s)]["degradation_gap"] for s in SEEDS_10]),
            "ood_jitter_4ms": summarize([per_seed[c][str(s)]["ood_by_regime"]["jitter_4ms"] for s in SEEDS_10]),
            "ood_dropout_30pct": summarize([per_seed[c][str(s)]["ood_by_regime"]["dropout_30pct"] for s in SEEDS_10]),
            "ood_rate_scale_1_5x": summarize([per_seed[c][str(s)]["ood_by_regime"]["rate_scale_1_5x"] for s in SEEDS_10]),
            "total_wall_s_10seeds": float(sum(per_seed[c][str(s)]["wall_s"] for s in SEEDS_10)),
            "device": per_seed[c]["101"]["device"],
            "per_seed": per_seed[c],
        }
    best_uan = max(["UAN_ThreeFactor_STDP", "UAN_Full_Compartmental"], key=lambda k: summary[k]["mean_ood_acc"]["mean"])
    pm_deg = summary["ParamMatched_Linear_8p"]["degradation_gap"]["mean"]
    u_ood = summary[best_uan]["mean_ood_acc"]["mean"]
    u_deg = summary[best_uan]["degradation_gap"]["mean"]
    passed = (u_ood >= 0.80) and (u_deg <= pm_deg + 1e-9)
    decision = "Retain" if passed else ("Refine" if u_ood >= 0.65 else "Reject")
    print(f"  [Cap 6] Best UAN ({best_uan}): OOD={u_ood:.3f} (gap={u_deg:+.3f}) vs PM_Lin OOD={summary['ParamMatched_Linear_8p']['mean_ood_acc']['mean']:.3f} (gap={pm_deg:+.3f}) -> {decision}", flush=True)
    return {
        "capability": "6_generalization",
        "preregistered_threshold": "OOD accuracy >= 0.80 AND degradation <= parameter-matched baseline",
        "best_uan_variant": best_uan,
        "passed": passed,
        "decision": decision,
        "split": {"train_clean": 80, "val_clean": 40, "test_id": 60, "test_ood_each": 60, "seeds": SEEDS_10},
        "conditions": summary,
    }


# =============================================================================
# CAPABILITY 7: STABILITY (Partial Conflict & Full Reversal, zero replay)
# =============================================================================

def _gen_stab_trials(rng: np.random.Generator, n_trials: int, mapping: str, duration_ms: float = 40.0, dt_ms: float = 0.5):
    """4-channel trials:
      - t1:         y=0 -> (0, 1), y=1 -> (2, 3)
      - partial_t2: y=0 -> (0, 2), y=1 -> (1, 3)  [channels 1 & 2 flip labels; 50% conflict]
      - full_t2:    y=0 -> (2, 3), y=1 -> (0, 1)  [all 4 channels flip labels; 100% reversal]
    """
    T = int(round(duration_ms / dt_ms))
    cue_steps = int(round(25.0 / dt_ms))
    trials = []
    for i in range(n_trials):
        y = i % 2
        sp = np.zeros((T, 4), dtype=np.float32)
        if mapping == "t1":
            active = (0, 1) if y == 0 else (2, 3)
        elif mapping == "partial_t2":
            active = (0, 2) if y == 0 else (1, 3)
        else:
            active = (2, 3) if y == 0 else (0, 1)
        for ch in range(4):
            if ch in active:
                for tm in np.linspace(5.0, 22.0, 4) + rng.uniform(-1.5, 1.5, size=4):
                    sp[int(np.clip(round(tm / dt_ms), 1, cue_steps - 1)), ch] = 1.0
            else:
                mask = rng.random(cue_steps - 2) < 0.04
                sp[2:cue_steps, ch] = mask.astype(np.float32)
        trials.append((sp, y))
    rng.shuffle(trials)
    return trials


def _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed: int, kind: str) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    if kind == "linear":
        model = nn.Linear(4, 2, bias=False)
        edges = 8
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        is_seq = False
    elif kind == "mlp":
        model = nn.Sequential(nn.Linear(4, 18), nn.ReLU(), nn.Linear(18, 2))
        edges = 4 * 18 + 18 * 2
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        is_seq = False
    else:
        class GRUClf(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(4, 6, batch_first=True)
                self.fc = nn.Linear(6, 2)
            def forward(self, x):
                _, h = self.gru(x)
                return self.fc(h[-1])
        model = GRUClf()
        edges = 4 * 6 + 36 + 12
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        is_seq = True

    loss_fn = nn.CrossEntropyLoss()

    def _fit_online(ds):
        for sp, y in ds:
            x = torch.tensor(sp[None, :, :], dtype=torch.float32) if is_seq else torch.tensor(sp.sum(axis=0)[None, :], dtype=torch.float32)
            yt = torch.tensor([y], dtype=torch.long)
            opt.zero_grad(); loss_fn(model(x), yt).backward(); opt.step()

    def _eval(ds):
        with torch.no_grad():
            if is_seq:
                x = torch.tensor(np.stack([sp for sp, _ in ds], axis=0), dtype=torch.float32)
            else:
                x = torch.tensor(np.stack([sp.sum(axis=0) for sp, _ in ds], axis=0), dtype=torch.float32)
            y = torch.tensor([yy for _, yy in ds], dtype=torch.long)
            return float((model(x).argmax(dim=1) == y).float().mean().item())

    _fit_online(t1_tr)
    acc_t1_b = _eval(t1_te)
    _fit_online(t2_tr)
    acc_t2 = _eval(t2_te)
    acc_t1_a = _eval(t1_te)
    return {
        "trainable_params": count_params(model), "total_params": count_params(model),
        "directed_edges": edges,
        "acc_t1_before": acc_t1_b, "acc_t2": acc_t2, "acc_t1_after": acc_t1_a,
        "forgetting": float(acc_t1_b - acc_t1_a),
        "joint_score": float(0.5 * (acc_t1_a + acc_t2)),
        "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float32)",
    }


def _cap7_one_seed(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(1)
    t1_tr = _gen_stab_trials(np.random.default_rng(seed + 7100), 60, "t1")
    t1_te = _gen_stab_trials(np.random.default_rng(seed + 7200), 40, "t1")
    regimes = {
        "partial_conflict": (
            _gen_stab_trials(np.random.default_rng(seed + 7300), 60, "partial_t2"),
            _gen_stab_trials(np.random.default_rng(seed + 7400), 40, "partial_t2"),
        ),
        "full_reversal": (
            _gen_stab_trials(np.random.default_rng(seed + 7500), 60, "full_t2"),
            _gen_stab_trials(np.random.default_rng(seed + 7600), 40, "full_t2"),
        ),
    }

    out: Dict[str, Any] = {}
    for rname, (t2_tr, t2_te) in regimes.items():
        rdict: Dict[str, Any] = {}
        for cond in ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP"]:
            t0 = time.perf_counter()
            clf = UANMicrocircuitClassifier(n_in=4, condition=cond, seed=seed, dt_ms=0.5, sequence_mode=False, eta=0.22, tau_e_ms=120.0)
            if clf.use_stdp:
                for sp, y in t1_tr:
                    clf.run_trial(sp, target_y=y, learn=True)
            acc_t1_b = sum(1 for sp, y in t1_te if clf.run_trial(sp, learn=False)[0] == y) / len(t1_te)
            if clf.use_stdp:
                for sp, y in t2_tr:
                    clf.run_trial(sp, target_y=y, learn=True)
            acc_t2 = sum(1 for sp, y in t2_te if clf.run_trial(sp, learn=False)[0] == y) / len(t2_te)
            acc_t1_a = sum(1 for sp, y in t1_te if clf.run_trial(sp, learn=False)[0] == y) / len(t1_te)
            rdict[cond] = {
                "trainable_params": clf.trainable_params, "total_params": clf.total_params,
                "directed_edges": clf.directed_edges,
                "acc_t1_before": acc_t1_b, "acc_t2": acc_t2, "acc_t1_after": acc_t1_a,
                "forgetting": float(acc_t1_b - acc_t1_a),
                "joint_score": float(0.5 * (acc_t1_a + acc_t2)),
                "wall_s": time.perf_counter() - t0, "device": "cpu (1-thread float64)",
            }
        rdict["ParamMatched_Linear_8p"] = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "linear")
        rdict["Conv_MLP_130p"] = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "mlp")
        rdict["Conv_GRU_230p"] = _run_online_torch_stability(t1_tr, t1_te, t2_tr, t2_te, seed, "gru")
        out[rname] = rdict
    return seed, out


def run_cap7() -> Dict[str, Any]:
    print("[Cap 7: Stability] Running 10 seeds x 2 regimes (workers=4)...", flush=True)
    conds = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "ParamMatched_Linear_8p", "Conv_MLP_130p", "Conv_GRU_230p"]
    per_reg: Dict[str, Dict[str, Dict[str, Any]]] = {
        "partial_conflict": {c: {} for c in conds},
        "full_reversal": {c: {} for c in conds},
    }
    with ProcessPoolExecutor(max_workers=3) as ex:
        for s, r in ex.map(_cap7_one_seed, SEEDS_10):
            for reg in ("partial_conflict", "full_reversal"):
                for c in conds:
                    per_reg[reg][c][str(s)] = r[reg][c]
            p_s = r["partial_conflict"]["UAN_ThreeFactor_STDP"]
            f_s = r["full_reversal"]["UAN_ThreeFactor_STDP"]
            print(f"  [Cap 7] seed {s}: Partial T2={p_s['acc_t2']:.2f}/J={p_s['joint_score']:.2f} | Full T2={f_s['acc_t2']:.2f}/J={f_s['joint_score']:.2f}", flush=True)

    reg_summary = {}
    for reg in ("partial_conflict", "full_reversal"):
        csum = {}
        for c in conds:
            ps = per_reg[reg][c]
            csum[c] = {
                "trainable_params": ps["101"]["trainable_params"],
                "total_params": ps["101"]["total_params"],
                "directed_edges": ps["101"]["directed_edges"],
                "acc_t1_before": summarize([ps[str(s)]["acc_t1_before"] for s in SEEDS_10]),
                "acc_t2": summarize([ps[str(s)]["acc_t2"] for s in SEEDS_10]),
                "acc_t1_after": summarize([ps[str(s)]["acc_t1_after"] for s in SEEDS_10]),
                "forgetting": summarize([ps[str(s)]["forgetting"] for s in SEEDS_10]),
                "joint_score": summarize([ps[str(s)]["joint_score"] for s in SEEDS_10]),
                "total_wall_s_10seeds": float(sum(ps[str(s)]["wall_s"] for s in SEEDS_10)),
                "device": ps["101"]["device"],
                "per_seed": ps,
            }
        u = csum["UAN_ThreeFactor_STDP"]
        pm = csum["ParamMatched_Linear_8p"]
        gate_ok = (u["acc_t2"]["mean"] >= 0.70) and (u["joint_score"]["mean"] > pm["joint_score"]["mean"])
        reg_summary[reg] = {
            "passed_regime": gate_ok,
            "uan_acc_t2_ge_070": bool(u["acc_t2"]["mean"] >= 0.70),
            "uan_joint_gt_param_matched": bool(u["joint_score"]["mean"] > pm["joint_score"]["mean"]),
            "conditions": csum,
        }

    # Must clear acquisition gate (Acc_T2 >= 0.70) AND joint > ParamMatched on BOTH regimes to Retain
    passed = reg_summary["partial_conflict"]["passed_regime"] and reg_summary["full_reversal"]["passed_regime"]
    any_t2 = reg_summary["partial_conflict"]["uan_acc_t2_ge_070"] or reg_summary["full_reversal"]["uan_acc_t2_ge_070"]
    decision = "Retain" if passed else ("Refine" if any_t2 else "Reject")
    print(f"  [Cap 7] Partial pass={reg_summary['partial_conflict']['passed_regime']}, Full pass={reg_summary['full_reversal']['passed_regime']} -> {decision}", flush=True)
    return {
        "capability": "7_stability",
        "preregistered_threshold": "Acc_T2 >= 0.70 (no rigidity deadlock) AND joint score > parameter-matched baseline",
        "forgetting_definition": "Forgetting = Acc_T1_before - Acc_T1_after",
        "passed": passed,
        "decision": decision,
        "split": {"task1_train": 60, "task2_train": 60, "task1_test": 40, "task2_test": 40, "seeds": SEEDS_10},
        "regimes": reg_summary,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True, choices=["3", "5", "6", "7"])
    args = ap.parse_args()
    out_dir = REPO_ROOT / "docs" / "validation"
    fn_map = {"3": run_cap3, "5": run_cap5, "6": run_cap6, "7": run_cap7}
    res = fn_map[args.cap]()
    (out_dir / f"V0_7_0_CAP{args.cap}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"CAP{args.cap}_DONE", flush=True)
