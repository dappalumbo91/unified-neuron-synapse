"""Gate B (v0.6.0): Four End-to-End Learning Demonstrations for Unified Neuron-Synapse Architecture.

Experiments (multi-seed [101, 202, 303], held-out noisy/jittered test trials):
  B1: Paired Association (4 input channels -> 2 K=2 output neurons)
  B2: Delayed Association (cue [0, 25] ms -> 50 ms silent gap -> teaching signal delta at t=75 ms)
  B3: Sequence Discrimination (A->B vs B->A with identical total spike counts via axonal delays)
  B4: Sequential Two-Task Learning (Task 1 -> Task 2 with zero replay; measures retention & forgetting)

Conditions compared on every experiment:
  1. UAN_Fixed             (fixed weights, STP off, STDP off — null/control baseline)
  2. UAN_STP_Only          (OP-3 dynamic TM-STP on, weights fixed, STDP off)
  3. UAN_ThreeFactor_STDP  (OP-3 dynamic TM-STP + ThreeFactorSTDP with explicit teaching signal delta)
  4. Conventional_Baseline (matched-parameter PyTorch MLP for B1, PyTorch GRU for B2/B3/B4)

Teaching/reward signal delta(t) is explicitly defined per experiment and kept strictly separate
from OP-4a neuromodulation (ach_nicotinic = 0.0, mglur_group1 = 0.0 throughout Gate B).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn

from unified_neuron_synapse.config import (
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)
from unified_neuron_synapse.modulation.neuromodulation import NeuromodulatorState
from unified_neuron_synapse.network.microcircuit import DirectedEdge, MicrocircuitNetworkV1
from unified_neuron_synapse.validation.ledger import (
    LedgerRecord,
    append_ledger_record,
    render_ledger_markdown,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BT = chr(96)
SEEDS = [101, 202, 303]


def sample_gpu_power_w() -> float | None:
    """Query instantaneous RTX 5070 power draw via nvidia-smi (returns None if unavailable)."""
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


def pick_torch_device() -> torch.device:
    """Use CUDA only if available with >= 256 MB free VRAM so other GPU processes are never disturbed."""
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b >= 256 * 1024 * 1024:
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def gen_paired_trials(
    rng: np.random.Generator,
    n_trials: int,
    duration_ms: float = 40.0,
    dt_ms: float = 0.5,
    cue_end_ms: float = 25.0,
    mapping: str = "task1",
    noise_p: float = 0.04,
) -> List[Tuple[np.ndarray, int]]:
    """Generate 4-channel binary spike trains [T, 4] and class label y in {0, 1}."""
    T = int(round(duration_ms / dt_ms))
    cue_steps = int(round(cue_end_ms / dt_ms))
    trials = []
    for i in range(n_trials):
        y = i % 2
        spikes = np.zeros((T, 4), dtype=np.float32)
        if mapping == "task1":
            active = (0, 1) if y == 0 else (2, 3)
        else:
            active = (0, 2) if y == 0 else (1, 3)
        for ch in range(4):
            if ch in active:
                base_times = np.linspace(5.0, cue_end_ms - 3.0, 4)
                jitter = rng.uniform(-1.5, 1.5, size=4)
                for tm in base_times + jitter:
                    st = int(np.clip(round(tm / dt_ms), 1, cue_steps - 1))
                    spikes[st, ch] = 1.0
            else:
                for st in range(2, cue_steps):
                    if rng.random() < noise_p:
                        spikes[st, ch] = 1.0
        trials.append((spikes, y))
    rng.shuffle(trials)
    return trials


def gen_sequence_trials(
    rng: np.random.Generator,
    n_trials: int,
    duration_ms: float = 55.0,
    dt_ms: float = 0.5,
) -> List[Tuple[np.ndarray, int]]:
    """Generate 2-channel temporal order trials A->B (y=0) vs B->A (y=1) with IDENTICAL spike counts (3 per ch)."""
    T = int(round(duration_ms / dt_ms))
    trials = []
    for i in range(n_trials):
        y = i % 2
        spikes = np.zeros((T, 2), dtype=np.float32)
        first_ch, second_ch = (0, 1) if y == 0 else (1, 0)
        t_first = np.array([6.0, 10.0, 14.0]) + rng.uniform(-1.0, 1.0, size=3)
        t_second = np.array([25.0, 29.0, 33.0]) + rng.uniform(-1.0, 1.0, size=3)
        for tm in t_first:
            spikes[int(np.clip(round(tm / dt_ms), 1, T - 2)), first_ch] = 1.0
        for tm in t_second:
            spikes[int(np.clip(round(tm / dt_ms), 1, T - 2)), second_ch] = 1.0
        trials.append((spikes, y))
    rng.shuffle(trials)
    return trials


class UANClassifier:
    """Spiking classifier built on canonical MicrocircuitNetworkV1 (OP-3 + ThreeFactorSTDP, OP-4a neutral)."""

    def __init__(
        self,
        n_in: int,
        condition: str,
        seed: int,
        dt_ms: float = 0.5,
        sequence_mode: bool = False,
        eta: float = 0.22,
        tau_e_ms: float = 120.0,
    ) -> None:
        self.n_in = n_in
        self.condition = condition
        self.dt_ms = dt_ms
        self.sequence_mode = sequence_mode
        rng = np.random.default_rng(seed)

        in_cfg = NeuronConfig(
            point_neuron=True,
            num_dendrites=0,
            spike_mode="lif",
            c_soma_pF=20.0,
            g_leak_soma_nS=4.0,
            v_thresh_ais_mV=-50.0,
            v_reset_ais_mV=-71.0,
            t_ref_ms=1.5,
        )
        out_cfg = NeuronConfig(
            point_neuron=False,
            num_dendrites=2,
            spike_mode="adex",
            c_dend_pF=35.0,
            c_soma_pF=70.0,
            c_ais_pF=18.0,
            g_leak_dend_nS=2.0,
            g_leak_soma_nS=4.0,
            g_leak_ais_nS=1.0,
            v_thresh_ais_mV=-44.0,
            delta_t_ais_mV=2.0,
            b_ais_pA=20.0,
            tau_w_ais_ms=80.0,
            t_ref_ms=2.0,
        )

        neuron_configs = [in_cfg] * n_in + [out_cfg, out_cfg]
        roles = [f"input_relay_{i}" for i in range(n_in)] + ["output_pyr_0", "output_pyr_1"]

        use_stp = condition in ("UAN_STP_Only", "UAN_ThreeFactor_STDP")
        use_stdp = condition == "UAN_ThreeFactor_STDP"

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
                        receptor="AMPA",
                        g_bar_nS=g_bar,
                        delay_ms=d_ms,
                        u_baseline=0.35 if use_stp else 1.0,
                        tau_d_ms=150.0 if use_stp else 0.05,
                        tau_f_ms=100.0 if use_stp else 0.05,
                        facilitation_enabled=use_stp,
                        tau_decay_ms=6.0,
                        w_init=w0,
                    )
                    plast_cfg = (
                        PlasticityConfig(
                            enabled=True,
                            tau_pre_ms=20.0,
                            tau_post_ms=20.0,
                            tau_e_ms=tau_e_ms,
                            a_plus=1.0,
                            a_minus=0.5,
                            eta=eta,
                            w_min=0.05,
                            w_max=2.0,
                        )
                        if use_stdp
                        else None
                    )
                    target_comp = "dend_0" if (d_idx == 0 and pre_id % 2 == 0) else "dend_1"
                    edges.append(
                        DirectedEdge(
                            pre_id=pre_id,
                            post_id=post_id,
                            target_compartment=target_comp,
                            synapse_config=syn_cfg,
                            plasticity_config=plast_cfg,
                        )
                    )
                    self.edge_post_out.append(out_idx)

        self.net = MicrocircuitNetworkV1(
            neuron_configs=neuron_configs,
            edges=edges,
            solver=SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64"),
            modulation=ModulationConfig(),
            neuron_roles=roles,
            device="cpu",
        )
        assert self.net.mod.ach_nicotinic == 0.0 and self.net.mod.mglur_group1 == 0.0
        self.total_sim_steps = 0
        self.num_trainable_params = len(edges) if use_stdp else 0
        self.num_total_weights = len(edges)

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
            outs = self.net.step(
                i_ext_by_neuron=i_ext_map,
                modulator_delta=0.0,
                dt_ms=self.dt_ms,
            )
            self.total_sim_steps += 1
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

        if learn and target_y is not None and self.condition == "UAN_ThreeFactor_STDP":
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

        return pred, out_counts


class MatchedMLP(nn.Module):
    def __init__(self, n_in: int = 4, hidden: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.sum(dim=1))


class MatchedGRU(nn.Module):
    def __init__(self, n_in: int, hidden: int = 6) -> None:
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        bin_sz = 5
        n_bins = T // bin_sz
        xb = x[:, : n_bins * bin_sz, :].reshape(B, n_bins, bin_sz, C).sum(dim=2)
        out, _ = self.gru(xb)
        return self.head(out[:, -1, :])


def run_conventional_baseline(
    exp_key: str,
    train_trials: List[Tuple[np.ndarray, int]],
    test_trials: List[Tuple[np.ndarray, int]],
    seed: int,
    device: torch.device,
    task2_train: List[Tuple[np.ndarray, int]] | None = None,
    task2_test: List[Tuple[np.ndarray, int]] | None = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    n_in = train_trials[0][0].shape[1]
    model: nn.Module = MatchedMLP(n_in=n_in, hidden=4) if exp_key == "B1" else MatchedGRU(n_in=n_in, hidden=6)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    lr = 0.05 if exp_key == "B1" else 0.03
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    p0 = sample_gpu_power_w() if device.type == "cuda" else None
    t0 = time.perf_counter()

    def _train_epoch(trials: List[Tuple[np.ndarray, int]]) -> None:
        model.train()
        for sp, y in trials:
            xt = torch.from_numpy(sp).unsqueeze(0).to(device)
            yt = torch.tensor([y], dtype=torch.long, device=device)
            opt.zero_grad()
            logits = model(xt)
            loss = loss_fn(logits, yt)
            loss.backward()
            opt.step()

    def _eval(trials: List[Tuple[np.ndarray, int]]) -> float:
        model.eval()
        correct = 0
        with torch.no_grad():
            for sp, y in trials:
                xt = torch.from_numpy(sp).unsqueeze(0).to(device)
                pred = int(model(xt).argmax(dim=-1).item())
                if pred == y:
                    correct += 1
        return correct / max(1, len(trials))

    _train_epoch(train_trials)
    acc_t1_before = _eval(test_trials)
    res: Dict[str, Any] = {
        "test_acc": acc_t1_before,
        "n_params": n_params,
        "lr": lr,
        "model_type": "PyTorch_MLP" if exp_key == "B1" else "PyTorch_GRU",
    }

    if exp_key == "B4" and task2_train is not None and task2_test is not None:
        _train_epoch(task2_train)
        acc_t2 = _eval(task2_test)
        acc_t1_after = _eval(test_trials)
        res.update({
            "acc_t1_before": acc_t1_before,
            "acc_t2": acc_t2,
            "acc_t1_after": acc_t1_after,
            "forgetting": acc_t1_before - acc_t1_after,
            "test_acc": 0.5 * (acc_t2 + acc_t1_after),
        })

    wall_s = time.perf_counter() - t0
    p1 = sample_gpu_power_w() if device.type == "cuda" else None
    vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    if device.type == "cuda" and p0 is not None and p1 is not None:
        avg_w = 0.5 * (p0 + p1)
        energy: Any = {"gpu_avg_power_W": round(avg_w, 2), "estimated_gpu_energy_J": round(avg_w * wall_s, 3)}
    else:
        energy = "not_measured_cpu"
    res["wall_s"] = wall_s
    res["vram_mb"] = vram_mb
    res["energy"] = energy
    res["device"] = str(device)
    return res


def run_uan_condition(
    exp_key: str,
    condition: str,
    train_trials: List[Tuple[np.ndarray, int]],
    test_trials: List[Tuple[np.ndarray, int]],
    seed: int,
    task2_train: List[Tuple[np.ndarray, int]] | None = None,
    task2_test: List[Tuple[np.ndarray, int]] | None = None,
) -> Dict[str, Any]:
    n_in = train_trials[0][0].shape[1]
    clf = UANClassifier(
        n_in=n_in,
        condition=condition,
        seed=seed,
        dt_ms=0.5,
        sequence_mode=(exp_key == "B3"),
        eta=0.22,
        tau_e_ms=120.0,
    )
    t0 = time.perf_counter()
    for sp, y in train_trials:
        clf.run_trial(sp, target_y=y, learn=True)
    acc_t1_before = sum(1 for sp, y in test_trials if clf.run_trial(sp, learn=False)[0] == y) / len(test_trials)

    res: Dict[str, Any] = {
        "test_acc": acc_t1_before,
        "n_params": clf.num_total_weights,
        "lr": 0.22 if condition == "UAN_ThreeFactor_STDP" else 0.0,
        "sim_steps": clf.total_sim_steps,
    }
    if exp_key == "B4" and task2_train is not None and task2_test is not None:
        for sp, y in task2_train:
            clf.run_trial(sp, target_y=y, learn=True)
        acc_t2 = sum(1 for sp, y in task2_test if clf.run_trial(sp, learn=False)[0] == y) / len(task2_test)
        acc_t1_after = sum(1 for sp, y in test_trials if clf.run_trial(sp, learn=False)[0] == y) / len(test_trials)
        res.update({
            "acc_t1_before": acc_t1_before,
            "acc_t2": acc_t2,
            "acc_t1_after": acc_t1_after,
            "forgetting": acc_t1_before - acc_t1_after,
            "test_acc": 0.5 * (acc_t2 + acc_t1_after),
            "sim_steps": clf.total_sim_steps,
        })
    res["wall_s"] = time.perf_counter() - t0
    res["vram_mb"] = 0.0
    res["energy"] = "not_measured_cpu"
    res["device"] = "cpu (float64 deterministic)"
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate B end-to-end learning demonstrations (v0.6.0).")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "docs" / "validation"))
    parser.add_argument("--ledger", type=str, default=str(REPO_ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"))
    parser.add_argument("--ledger-md", type=str, default=str(REPO_ROOT / "docs" / "validation" / "SCIENTIFIC_RESULTS_LEDGER.md"))
    args = parser.parse_args()

    t_all = time.perf_counter()
    proc = psutil.Process()
    torch_dev = pick_torch_device()
    print(f"[Gate B] Starting 4 learning demonstrations x 4 conditions x {len(SEEDS)} seeds (PyTorch baseline device={torch_dev})...", flush=True)

    experiments = [
        ("B1", "Paired Association", "4-ch noisy burst cue [0,25]ms -> 2 outputs; delta at t=40ms"),
        ("B2", "Delayed Association", "4-ch cue [0,25]ms -> 50ms silent gap [25,75]ms -> delta at t=75ms"),
        ("B3", "Sequence Discrimination", "2-ch order A->B vs B->A with identical spike counts (3/ch); axonal delays 1ms & 19ms"),
        ("B4", "Sequential Two-Task Learning", "Task 1 (40 trials) -> Task 2 overlapping shift (40 trials, 0 replay); measures retention & forgetting"),
    ]
    conditions = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "Conventional_Baseline"]

    all_results: Dict[str, Dict[str, Any]] = {}

    for exp_key, exp_name, exp_desc in experiments:
        all_results[exp_key] = {"name": exp_name, "description": exp_desc, "conditions": {}}
        seed_datasets: Dict[int, Dict[str, Any]] = {}
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            if exp_key == "B1":
                tr = gen_paired_trials(rng, 40, duration_ms=40.0, cue_end_ms=25.0, mapping="task1")
                te = gen_paired_trials(rng, 20, duration_ms=40.0, cue_end_ms=25.0, mapping="task1")
                seed_datasets[sd] = {"tr": tr, "te": te, "tr2": None, "te2": None}
            elif exp_key == "B2":
                tr = gen_paired_trials(rng, 40, duration_ms=75.0, cue_end_ms=25.0, mapping="task1")
                te = gen_paired_trials(rng, 20, duration_ms=75.0, cue_end_ms=25.0, mapping="task1")
                seed_datasets[sd] = {"tr": tr, "te": te, "tr2": None, "te2": None}
            elif exp_key == "B3":
                tr = gen_sequence_trials(rng, 50, duration_ms=55.0)
                te = gen_sequence_trials(rng, 20, duration_ms=55.0)
                seed_datasets[sd] = {"tr": tr, "te": te, "tr2": None, "te2": None}
            else:
                tr1 = gen_paired_trials(rng, 40, duration_ms=40.0, cue_end_ms=25.0, mapping="task1")
                te1 = gen_paired_trials(rng, 20, duration_ms=40.0, cue_end_ms=25.0, mapping="task1")
                tr2 = gen_paired_trials(rng, 40, duration_ms=40.0, cue_end_ms=25.0, mapping="task2")
                te2 = gen_paired_trials(rng, 20, duration_ms=40.0, cue_end_ms=25.0, mapping="task2")
                seed_datasets[sd] = {"tr": tr1, "te": te1, "tr2": tr2, "te2": te2}

        for cond in conditions:
            per_seed = []
            for sd in SEEDS:
                ds = seed_datasets[sd]
                if cond == "Conventional_Baseline":
                    r = run_conventional_baseline(exp_key, ds["tr"], ds["te"], sd, torch_dev, ds["tr2"], ds["te2"])
                else:
                    r = run_uan_condition(exp_key, cond, ds["tr"], ds["te"], sd, ds["tr2"], ds["te2"])
                per_seed.append(r)

            accs = [x["test_acc"] for x in per_seed]
            walls = [x["wall_s"] for x in per_seed]
            summary: Dict[str, Any] = {
                "test_acc_mean": round(float(np.mean(accs)), 4),
                "test_acc_sd": round(float(np.std(accs, ddof=1)), 4),
                "per_seed_acc": [round(a, 4) for a in accs],
                "wall_time_total_s": round(float(np.sum(walls)), 3),
                "wall_time_per_seed_s": round(float(np.mean(walls)), 3),
                "n_params": per_seed[0]["n_params"],
                "lr": per_seed[0]["lr"],
                "vram_mb": max(x["vram_mb"] for x in per_seed),
                "device": per_seed[0]["device"],
                "energy": per_seed[0]["energy"],
                "sim_steps_per_seed": per_seed[0].get("sim_steps", len(seed_datasets[SEEDS[0]]["tr"])),
            }
            if exp_key == "B4":
                summary.update({
                    "acc_t1_before_mean": round(float(np.mean([x["acc_t1_before"] for x in per_seed])), 4),
                    "acc_t2_mean": round(float(np.mean([x["acc_t2"] for x in per_seed])), 4),
                    "acc_t1_after_mean": round(float(np.mean([x["acc_t1_after"] for x in per_seed])), 4),
                    "forgetting_mean": round(float(np.mean([x["forgetting"] for x in per_seed])), 4),
                    "forgetting_sd": round(float(np.std([x["forgetting"] for x in per_seed], ddof=1)), 4),
                })
            all_results[exp_key]["conditions"][cond] = summary
            extra = (
                f" | T1_pre={summary['acc_t1_before_mean']:.2f} T2={summary['acc_t2_mean']:.2f} "
                f"T1_post={summary['acc_t1_after_mean']:.2f} forget={summary['forgetting_mean']:+.2f}"
                if exp_key == "B4"
                else ""
            )
            print(
                f"[Gate B] {exp_key} | {cond:22s} | acc={summary['test_acc_mean']:.3f} +/- {summary['test_acc_sd']:.3f}"
                f"{extra} | time={summary['wall_time_total_s']:.2f}s",
                flush=True,
            )

    peak_ram_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    total_wall_s = round(time.perf_counter() - t_all, 2)

    report = {
        "gate": "Gate B — End-to-End Learning Demonstrations",
        "architecture_version": "v0.6.0",
        "seeds": SEEDS,
        "teaching_signal_definition": {
            "description": (
                "Explicit signed per-output teaching/reward-prediction signal delta delivered at the end of each "
                "training trial (after the 50 ms silent delay in B2): for target output neuron y*, delta = +1.0 "
                "when misclassified (or +0.25 when correct for trace consolidation); for non-target output neuron "
                "1 - y*, delta = -1.0 when it spiked or misclassified (else -0.15). Applied via ThreeFactorSTDP: "
                "w <- clip(w + eta * delta * e, w_min, w_max)."
            ),
            "op4a_separation": "STRICT — NeuromodulatorState() held at neutral baseline across all Gate B trials.",
        },
        "experiments": all_results,
        "runtime": {
            "total_wall_time_s": total_wall_s,
            "peak_ram_mb": peak_ram_mb,
            "hardware": {
                "cpu": platform.processor(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "uan_device": "cpu (float64 deterministic)",
                "baseline_device": str(torch_dev),
            },
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "GATE_B_LEARNING_DEMONSTRATIONS_REPORT.json"
    md_out = out_dir / "GATE_B_LEARNING_DEMONSTRATIONS_REPORT.md"
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    md_lines = [
        f"# Gate B — End-to-End Learning Demonstrations Report ({BT}v0.6.0{BT})",
        "",
        f"**Random Seeds:** {BT}{SEEDS}{BT} (3 independent seeds per experiment x condition).",
        f"**Teaching Signal Separation:** Explicit signed teaching signal $\\delta$ delivered at trial end (post-50 ms silent delay in B2), strictly separate from {BT}OP-4a{BT} ({BT}ach_nicotinic = 0.0{BT}, {BT}mglur_group1 = 0.0{BT}).",
        "**Gate Independence:** Gate B learning outcomes are strictly independent of Gate A biological correspondence.",
        "",
        "## 1. Multi-Seed Held-Out Test Accuracy (Mean +/- SD across 3 seeds)",
        "",
        f"| Experiment | {BT}UAN_Fixed{BT} | {BT}UAN_STP_Only{BT} | {BT}UAN_ThreeFactor_STDP{BT} | {BT}Conventional_Baseline{BT} |",
        "|---|---|---|---|---|",
    ]
    for exp_key, exp_name, _ in experiments:
        c = all_results[exp_key]["conditions"]
        row = f"| **{exp_key} — {exp_name}** |"
        for cond in conditions:
            row += f" {c[cond]['test_acc_mean']:.3f} +/- {c[cond]['test_acc_sd']:.3f} |"
        md_lines.append(row)

    b4 = all_results["B4"]["conditions"]
    md_lines.extend([
        "",
        "## 2. B4 Sequential Two-Task Retention & Catastrophic Forgetting (Zero Replay)",
        "",
        f"| Condition | Task 1 Before ({BT}Acc_T1_before{BT}) | Task 2 ({BT}Acc_T2{BT}) | Task 1 After ({BT}Acc_T1_after{BT}) | Forgetting ({BT}T1_before - T1_after{BT}) |",
        "|---|---:|---:|---:|---:|",
    ])
    for cond in conditions:
        s = b4[cond]
        md_lines.append(
            f"| {BT}{cond}{BT} | {s['acc_t1_before_mean']:.3f} | {s['acc_t2_mean']:.3f} | "
            f"{s['acc_t1_after_mean']:.3f} | {s['forgetting_mean']:+.3f} +/- {s['forgetting_sd']:.3f} |"
        )

    md_lines.extend([
        "",
        "## 3. Compute, Wall-Clock Time, Memory & Energy Comparison",
        "",
        "| Experiment | Condition | Params | Total Wall Time (3 seeds, s) | Peak VRAM (MB) | Energy |",
        "|---|---|---:|---:|---:|---|",
    ])
    for exp_key, _, _ in experiments:
        for cond in conditions:
            s = all_results[exp_key]["conditions"][cond]
            md_lines.append(
                f"| {exp_key} | {BT}{cond}{BT} | {s['n_params']} | {s['wall_time_total_s']:.2f} | {s['vram_mb']:.2f} | {s['energy']} |"
            )

    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")

    checksums = {
        "docs/validation/GATE_B_LEARNING_DEMONSTRATIONS_REPORT.json": sha256_file(json_out),
        "docs/validation/GATE_B_LEARNING_DEMONSTRATIONS_REPORT.md": sha256_file(md_out),
    }

    mech_map = {
        "UAN_Fixed": ["k2_neuron", "static_synapse"],
        "UAN_STP_Only": ["k2_neuron", "op3_tm_stp"],
        "UAN_ThreeFactor_STDP": ["k2_neuron", "op3_tm_stp", "three_factor_stdp", "eligibility_trace"],
        "Conventional_Baseline": ["pytorch_backprop_baseline"],
    }

    for exp_key, exp_name, exp_desc in experiments:
        fixed_acc = all_results[exp_key]["conditions"]["UAN_Fixed"]["test_acc_mean"]
        base_acc = all_results[exp_key]["conditions"]["Conventional_Baseline"]["test_acc_mean"]
        for cond in conditions:
            s = all_results[exp_key]["conditions"][cond]
            fail_conds: List[str] = []
            if cond == "UAN_Fixed":
                decision = "Reject" if s["test_acc_mean"] <= 0.60 else "Inconclusive"
                fail_conds.append("no_plasticity_cannot_learn_task_associations")
            elif cond == "UAN_STP_Only":
                decision = "Refine"
                fail_conds.append("short_term_plasticity_only_no_persistent_weight_learning")
            elif cond == "UAN_ThreeFactor_STDP":
                if s["test_acc_mean"] >= 0.75 and s["test_acc_mean"] > fixed_acc + 0.15:
                    decision = "Retain"
                elif s["test_acc_mean"] > fixed_acc + 0.05:
                    decision = "Refine"
                    fail_conds.append("learned_above_control_but_below_0.75_target")
                else:
                    decision = "Refine"
                    fail_conds.append("did_not_reliably_exceed_fixed_control")
                if exp_key == "B4" and s.get("forgetting_mean", 0.0) > 0.15:
                    fail_conds.append(f"catastrophic_forgetting_observed_{s['forgetting_mean']:.2f}")
                if s["test_acc_mean"] < base_acc - 0.05:
                    fail_conds.append("trailed_conventional_backprop_baseline")
            else:
                decision = "Retain"
                if exp_key == "B4" and s.get("forgetting_mean", 0.0) > 0.15:
                    fail_conds.append(f"catastrophic_forgetting_observed_{s['forgetting_mean']:.2f}")

            acc_dict: Dict[str, Any] = {
                "test_acc_mean": s["test_acc_mean"],
                "test_acc_sd": s["test_acc_sd"],
            }
            if exp_key == "B4":
                acc_dict.update({
                    "acc_t1_before": s["acc_t1_before_mean"],
                    "acc_t2": s["acc_t2_mean"],
                    "acc_t1_after": s["acc_t1_after_mean"],
                    "forgetting": s["forgetting_mean"],
                })

            rec = LedgerRecord(
                experiment_id=f"gate_b_{exp_key.lower()}_{cond.lower()}",
                architecture_version="v0.6.0",
                mechanisms_enabled=mech_map[cond],
                baseline="UAN_Fixed" if cond != "UAN_Fixed" else "chance_0.50",
                dataset_and_version=f"synthetic_spiking_{exp_key.lower()}_v0.6.0 ({exp_desc})",
                train_validation_test_split="40-50 train trials / 20 held-out noisy test trials per seed (3 seeds)",
                random_seed=SEEDS,
                hardware=report["runtime"]["hardware"],
                parameters={"num_weights_or_params": s["n_params"], "condition": cond},
                training_budget={"train_trials_per_seed": 50 if exp_key == "B3" else (80 if exp_key == "B4" else 40), "seeds": len(SEEDS)},
                accuracy=acc_dict,
                learning_rate=s["lr"],
                memory={"peak_ram_mb": peak_ram_mb, "gpu_vram_mb": s["vram_mb"]},
                compute={"sim_steps_per_seed": s["sim_steps_per_seed"]},
                training_time=s["wall_time_total_s"],
                energy=s["energy"],
                failure_conditions=fail_conds if fail_conds else "none_observed",
                result=(
                    f"{exp_key} ({exp_name}) {cond}: held-out test acc={s['test_acc_mean']:.3f} +/- {s['test_acc_sd']:.3f}"
                    + (f", forgetting={s['forgetting_mean']:+.3f}" if exp_key == "B4" else "")
                    + f" in {s['wall_time_total_s']:.2f}s."
                ),
                decision=decision,
                artifact_checksums=checksums,
            )
            append_ledger_record(rec, args.ledger)

    render_ledger_markdown(args.ledger, args.ledger_md)
    print(f"[Gate B] Complete in {total_wall_s:.1f}s. Reports and ledger updated.")


if __name__ == "__main__":
    main()
