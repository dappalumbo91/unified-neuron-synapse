"""v0.6.1 Gate B Follow-Up: B3 Delayed-Arrival STDP Verification & B4 Shared-Synapse Interference Audit.

Preserves all v0.6.0 Gate B reports and ledger records untouched.
Writes NEW v0.6.1 artifacts:
- docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json
- docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.md
"""
from __future__ import annotations

import json
import os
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

from run_gate_b_learning import (  # noqa: E402
    MatchedGRU,
    UANClassifier,
    gen_sequence_trials,
)

SEEDS_3 = [101, 202, 303]
SEEDS_10 = list(range(101, 111))
SEEDS_ALL = sorted(set(SEEDS_3 + SEEDS_10))


def gen_reversal_trials(
    rng: np.random.Generator,
    n_trials: int,
    duration_ms: float = 40.0,
    dt_ms: float = 0.5,
    cue_end_ms: float = 25.0,
    reversed_labels: bool = False,
    noise_p: float = 0.04,
) -> List[Tuple[np.ndarray, int]]:
    """Generate 4-ch trials where Task 1 and Task 2 share 100% of channels/synapses with exact label reversal.

    Task 1 (reversed_labels=False): (0, 1) -> y=0, (2, 3) -> y=1.
    Task 2 (reversed_labels=True):  (0, 1) -> y=1, (2, 3) -> y=0.
    No single static weight vector can solve both tasks simultaneously (max Acc_T1 + Acc_T2 <= 1.0).
    """
    T = int(round(duration_ms / dt_ms))
    cue_steps = int(round(cue_end_ms / dt_ms))
    trials: List[Tuple[np.ndarray, int]] = []
    for i in range(n_trials):
        y = i % 2
        spikes = np.zeros((T, 4), dtype=np.float32)
        if not reversed_labels:
            active = (0, 1) if y == 0 else (2, 3)
        else:
            active = (2, 3) if y == 0 else (0, 1)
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


def gen_fresh_sequence_trials(
    rng: np.random.Generator,
    n_trials: int,
    duration_ms: float = 55.0,
    dt_ms: float = 0.5,
) -> List[Tuple[np.ndarray, int]]:
    """Newly generated held-out sequence instances with broader jitter and shifted onset (never tuned against)."""
    T = int(round(duration_ms / dt_ms))
    trials: List[Tuple[np.ndarray, int]] = []
    for i in range(n_trials):
        y = i % 2
        spikes = np.zeros((T, 2), dtype=np.float32)
        first_ch, second_ch = (0, 1) if y == 0 else (1, 0)
        onset_shift = float(rng.uniform(-1.5, 2.0))
        t_first = np.array([6.0, 10.0, 14.0]) + onset_shift + rng.uniform(-1.2, 1.2, size=3)
        t_second = np.array([25.0, 29.0, 33.0]) + onset_shift + rng.uniform(-1.2, 1.2, size=3)
        for tm in t_first:
            spikes[int(np.clip(round(tm / dt_ms), 1, T - 2)), first_ch] = 1.0
        for tm in t_second:
            spikes[int(np.clip(round(tm / dt_ms), 1, T - 2)), second_ch] = 1.0
        trials.append((spikes, y))
    rng.shuffle(trials)
    return trials


class ParamMatchedLinear(nn.Module):
    """Exact 8-parameter bias-free linear readout (4 features -> 2 outputs) for parameter-matched comparison."""

    def __init__(self, n_features: int = 4, n_out: int = 2) -> None:
        super().__init__()
        self.fc = nn.Linear(n_features, n_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _seq_features_4(sp: np.ndarray) -> np.ndarray:
    mid = sp.shape[0] // 2
    return np.concatenate([sp[:mid].sum(axis=0), sp[mid:].sum(axis=0)], axis=0).astype(np.float32)


def _paired_features_4(sp: np.ndarray) -> np.ndarray:
    return sp.sum(axis=0).astype(np.float32)


def run_param_matched_linear(
    train_trials, test_trials, seed: int, feature_fn,
    task2_train=None, task2_test=None, fresh_test=None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model = ParamMatchedLinear(4, 2)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 8
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for sp, y in train_trials:
        x = torch.tensor(feature_fn(sp), dtype=torch.float32).unsqueeze(0)
        yt = torch.tensor([y], dtype=torch.long)
        opt.zero_grad()
        loss_fn(model(x), yt).backward()
        opt.step()

    def _eval(trials):
        c = 0
        with torch.no_grad():
            for sp, y in trials:
                x = torch.tensor(feature_fn(sp), dtype=torch.float32).unsqueeze(0)
                if int(model(x).argmax(dim=-1).item()) == y:
                    c += 1
        return c / len(trials)

    acc_t1_before = _eval(test_trials)
    out: Dict[str, Any] = {"n_params": n_params, "test_acc": acc_t1_before, "device": "cpu (float32)"}
    if fresh_test is not None:
        out["fresh_test_acc"] = _eval(fresh_test)
    if task2_train is not None and task2_test is not None:
        for sp, y in task2_train:
            x = torch.tensor(feature_fn(sp), dtype=torch.float32).unsqueeze(0)
            yt = torch.tensor([y], dtype=torch.long)
            opt.zero_grad()
            loss_fn(model(x), yt).backward()
            opt.step()
        acc_t2 = _eval(task2_test)
        acc_t1_after = _eval(test_trials)
        out.update({
            "acc_t1_before": acc_t1_before,
            "acc_t2": acc_t2,
            "acc_t1_after": acc_t1_after,
            "forgetting": acc_t1_before - acc_t1_after,
            "test_acc": 0.5 * (acc_t2 + acc_t1_after),
        })
    out["wall_s"] = time.perf_counter() - t0
    return out


def run_gru_cpu(
    train_trials, test_trials, seed: int,
    task2_train=None, task2_test=None, fresh_test=None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    n_in = train_trials[0][0].shape[1]
    model = MatchedGRU(n_in, hidden=6)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for sp, y in train_trials:
        x = torch.tensor(sp, dtype=torch.float32).unsqueeze(0)
        yt = torch.tensor([y], dtype=torch.long)
        opt.zero_grad()
        loss_fn(model(x), yt).backward()
        opt.step()

    def _eval(trials):
        c = 0
        with torch.no_grad():
            for sp, y in trials:
                x = torch.tensor(sp, dtype=torch.float32).unsqueeze(0)
                if int(model(x).argmax(dim=-1).item()) == y:
                    c += 1
        return c / len(trials)

    acc_t1_before = _eval(test_trials)
    out: Dict[str, Any] = {"n_params": n_params, "test_acc": acc_t1_before, "device": "cpu (float32)"}
    if fresh_test is not None:
        out["fresh_test_acc"] = _eval(fresh_test)
    if task2_train is not None and task2_test is not None:
        for sp, y in task2_train:
            x = torch.tensor(sp, dtype=torch.float32).unsqueeze(0)
            yt = torch.tensor([y], dtype=torch.long)
            opt.zero_grad()
            loss_fn(model(x), yt).backward()
            opt.step()
        acc_t2 = _eval(task2_test)
        acc_t1_after = _eval(test_trials)
        out.update({
            "acc_t1_before": acc_t1_before,
            "acc_t2": acc_t2,
            "acc_t1_after": acc_t1_after,
            "forgetting": acc_t1_before - acc_t1_after,
            "test_acc": 0.5 * (acc_t2 + acc_t1_after),
        })
    out["wall_s"] = time.perf_counter() - t0
    return out


def _run_one_seed(seed: int) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
    torch.set_num_threads(1)
    # B3
    rng_tr = np.random.default_rng(seed + 1000)
    rng_te = np.random.default_rng(seed + 2000)
    rng_fresh = np.random.default_rng(seed + 10000)
    tr = gen_sequence_trials(rng_tr, 40)
    te = gen_sequence_trials(rng_te, 20)
    fresh_te = gen_fresh_sequence_trials(rng_fresh, 30)

    b3_seed: Dict[str, Any] = {}
    for cond in ("UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP"):
        t0 = time.perf_counter()
        clf = UANClassifier(n_in=2, condition=cond, seed=seed, dt_ms=0.5, sequence_mode=True, eta=0.22, tau_e_ms=120.0)
        for sp, y in tr:
            clf.run_trial(sp, target_y=y, learn=True)
        acc_orig = sum(1 for sp, y in te if clf.run_trial(sp, learn=False)[0] == y) / len(te)
        acc_fresh = sum(1 for sp, y in fresh_te if clf.run_trial(sp, learn=False)[0] == y) / len(fresh_te)
        b3_seed[cond] = {
            "n_params": clf.num_total_weights,
            "test_acc": acc_orig,
            "fresh_test_acc": acc_fresh,
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (float64 deterministic)",
        }
    b3_seed["ParamMatched_Linear_8p"] = run_param_matched_linear(tr, te, seed, _seq_features_4, fresh_test=fresh_te)
    b3_seed["Conventional_GRU_194p"] = run_gru_cpu(tr, te, seed, fresh_test=fresh_te)

    # B4_Interference
    rng1 = np.random.default_rng(seed + 3000)
    rng1_te = np.random.default_rng(seed + 4000)
    rng2 = np.random.default_rng(seed + 5000)
    rng2_te = np.random.default_rng(seed + 6000)
    t1_tr = gen_reversal_trials(rng1, 40, reversed_labels=False)
    t1_te = gen_reversal_trials(rng1_te, 20, reversed_labels=False)
    t2_tr = gen_reversal_trials(rng2, 40, reversed_labels=True)
    t2_te = gen_reversal_trials(rng2_te, 20, reversed_labels=True)

    b4_seed: Dict[str, Any] = {}
    for cond in ("UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP"):
        t0 = time.perf_counter()
        clf = UANClassifier(n_in=4, condition=cond, seed=seed, dt_ms=0.5, sequence_mode=False, eta=0.22, tau_e_ms=120.0)
        for sp, y in t1_tr:
            clf.run_trial(sp, target_y=y, learn=True)
        acc_t1_before = sum(1 for sp, y in t1_te if clf.run_trial(sp, learn=False)[0] == y) / len(t1_te)
        for sp, y in t2_tr:
            clf.run_trial(sp, target_y=y, learn=True)
        acc_t2 = sum(1 for sp, y in t2_te if clf.run_trial(sp, learn=False)[0] == y) / len(t2_te)
        acc_t1_after = sum(1 for sp, y in t1_te if clf.run_trial(sp, learn=False)[0] == y) / len(t1_te)
        b4_seed[cond] = {
            "n_params": clf.num_total_weights,
            "acc_t1_before": acc_t1_before,
            "acc_t2": acc_t2,
            "acc_t1_after": acc_t1_after,
            "forgetting": acc_t1_before - acc_t1_after,
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (float64 deterministic)",
        }
    b4_seed["ParamMatched_Linear_8p"] = run_param_matched_linear(
        t1_tr, t1_te, seed, _paired_features_4, task2_train=t2_tr, task2_test=t2_te
    )
    b4_seed["Conventional_GRU_230p"] = run_gru_cpu(
        t1_tr, t1_te, seed, task2_train=t2_tr, task2_test=t2_te
    )
    return seed, b3_seed, b4_seed


def summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    t_all = time.perf_counter()
    workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"[v0.6.1 Gate B Audit] Running {len(SEEDS_ALL)} seeds in parallel (workers={workers})...", flush=True)

    b3_conditions = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "ParamMatched_Linear_8p", "Conventional_GRU_194p"]
    b4_conditions = ["UAN_Fixed", "UAN_STP_Only", "UAN_ThreeFactor_STDP", "ParamMatched_Linear_8p", "Conventional_GRU_230p"]
    b3_per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in b3_conditions}
    b4_per_seed: Dict[str, Dict[str, Any]] = {c: {} for c in b4_conditions}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for seed, b3_s, b4_s in ex.map(_run_one_seed, SEEDS_ALL):
            for c in b3_conditions:
                b3_per_seed[c][str(seed)] = b3_s[c]
            for c in b4_conditions:
                b4_per_seed[c][str(seed)] = b4_s[c]
            print(f"  completed seed {seed} (B3 STDP orig={b3_s['UAN_ThreeFactor_STDP']['test_acc']:.2f}, fresh={b3_s['UAN_ThreeFactor_STDP']['fresh_test_acc']:.2f} | B4_Int STDP T1b={b4_s['UAN_ThreeFactor_STDP']['acc_t1_before']:.2f}, T2={b4_s['UAN_ThreeFactor_STDP']['acc_t2']:.2f}, T1a={b4_s['UAN_ThreeFactor_STDP']['acc_t1_after']:.2f})", flush=True)

    b3_summary: Dict[str, Any] = {}
    for cond in b3_conditions:
        b3_summary[cond] = {
            "n_params": b3_per_seed[cond]["101"]["n_params"],
            "seeds_3_orig": summarize([b3_per_seed[cond][str(s)]["test_acc"] for s in SEEDS_3]),
            "seeds_3_fresh": summarize([b3_per_seed[cond][str(s)]["fresh_test_acc"] for s in SEEDS_3]),
            "seeds_10_orig": summarize([b3_per_seed[cond][str(s)]["test_acc"] for s in SEEDS_10]),
            "seeds_10_fresh": summarize([b3_per_seed[cond][str(s)]["fresh_test_acc"] for s in SEEDS_10]),
            "total_wall_s_10seeds": sum(b3_per_seed[cond][str(s)]["wall_s"] for s in SEEDS_10),
            "per_seed": b3_per_seed[cond],
        }
        print(
            f"  [B3] {cond:24s} | 3s_orig={b3_summary[cond]['seeds_3_orig']['mean']:.3f}+/-{b3_summary[cond]['seeds_3_orig']['sd']:.3f}"
            f" | 10s_orig={b3_summary[cond]['seeds_10_orig']['mean']:.3f}+/-{b3_summary[cond]['seeds_10_orig']['sd']:.3f}"
            f" | 10s_fresh={b3_summary[cond]['seeds_10_fresh']['mean']:.3f}+/-{b3_summary[cond]['seeds_10_fresh']['sd']:.3f}",
            flush=True,
        )

    v060_b4_audit = {
        "task1_mapping": {"y=0": [0, 1], "y=1": [2, 3]},
        "task2_mapping": {"y=0": [0, 2], "y=1": [1, 3]},
        "shared_channels": [0, 1, 2, 3],
        "consistent_shortcut_channels": [0, 3],
        "conflicting_channels": [1, 2],
        "jointly_separable_by_single_static_weights": True,
        "finding": (
            "In v0.6.0 B4, although Task 1 and Task 2 shared all 4 input channels and 8 synapses, "
            "channel 0 mapped exclusively to y=0 in BOTH tasks and channel 3 mapped exclusively to y=1 in BOTH tasks. "
            "A single static weight vector emphasizing (ch0->Y0, ch3->Y1) solves both tasks simultaneously without conflict, "
            "explaining why neither UAN (0.767->0.767) nor GRU (0.517->0.600) exhibited forgetting. "
            "Therefore v0.6.0 B4 does NOT establish resistance to catastrophic forgetting."
        ),
    }

    b4_summary: Dict[str, Any] = {}
    for cond in b4_conditions:
        b4_summary[cond] = {
            "n_params": b4_per_seed[cond]["101"]["n_params"],
            "shared_synapses_fraction": 1.0,
            "acc_t1_before_10": summarize([b4_per_seed[cond][str(s)]["acc_t1_before"] for s in SEEDS_10]),
            "acc_t2_10": summarize([b4_per_seed[cond][str(s)]["acc_t2"] for s in SEEDS_10]),
            "acc_t1_after_10": summarize([b4_per_seed[cond][str(s)]["acc_t1_after"] for s in SEEDS_10]),
            "forgetting_10": summarize([b4_per_seed[cond][str(s)]["forgetting"] for s in SEEDS_10]),
            "forgetting_3": summarize([b4_per_seed[cond][str(s)]["forgetting"] for s in SEEDS_3]),
            "total_wall_s_10seeds": sum(b4_per_seed[cond][str(s)]["wall_s"] for s in SEEDS_10),
            "per_seed": b4_per_seed[cond],
        }
        print(
            f"  [B4_Int] {cond:24s} | T1b={b4_summary[cond]['acc_t1_before_10']['mean']:.3f}"
            f" | T2={b4_summary[cond]['acc_t2_10']['mean']:.3f}"
            f" | T1a={b4_summary[cond]['acc_t1_after_10']['mean']:.3f}"
            f" | Fgt={b4_summary[cond]['forgetting_10']['mean']:+.3f}+/-{b4_summary[cond]['forgetting_10']['sd']:.3f}",
            flush=True,
        )

    payload = {
        "version": "v0.6.1",
        "v0_6_0_historical_b3_stdp_acc": {"mean": 0.500, "sd": 0.000, "seeds": SEEDS_3},
        "v0_6_0_b4_structural_audit": v060_b4_audit,
        "b3_delayed_arrival_stdp": {
            "seeds_3": SEEDS_3,
            "seeds_10": SEEDS_10,
            "conditions": b3_summary,
        },
        "b4_interference_followup": {
            "task1_mapping": {"y=0": [0, 1], "y=1": [2, 3]},
            "task2_mapping": {"y=0": [2, 3], "y=1": [0, 1]},
            "shared_synapses_fraction": 1.0,
            "forgetting_definition": "Forgetting = Acc_T1_before - Acc_T1_after (positive = forgetting, negative = backward transfer)",
            "seeds_3": SEEDS_3,
            "seeds_10": SEEDS_10,
            "conditions": b4_summary,
        },
        "total_wall_s": time.perf_counter() - t_all,
    }

    out_json = REPO_ROOT / "docs" / "validation" / "GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[v0.6.1 Gate B Audit] Saved {out_json} in {payload['total_wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
