#!/usr/bin/env python3
"""v0.8.0 Phase 4: Generalization Ablations & GRU Baseline Audit.

Implements the frozen protocol in:
    docs/validation/V0_8_0_PHASE4_GENERALIZATION_PROTOCOL.md

Stages:
  - dev:        Dev/selection seeds 201..205 (B0, A, B, C, D + linear & GRU baselines)
  - dev_comb:   Dev/selection seeds 201..205 for principled combination(s) of winners
  - confirm:    Fresh confirmation seeds 301..310 (frozen winner(s) + B0 + baselines)
  - historical: Historical reference seeds 101..110 + detailed GRU audit diagnostic

All UAN / Integrated_Core runs execute in verified cpu_float64.
No core defaults are modified; all ablations are opt-in configurations / script wrappers.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse.config import SolverConfig
from unified_neuron_synapse.network.integrated_core import (
    AdaptationMechanismConfig,
    CoordinationMechanismConfig,
    IntegratedLearningNetwork,
    IntegratedNetworkConfig,
    LayerConfig,
    PlasticityMechanismConfig,
    ReadoutHeadConfig,
    RoutingConnectionConfig,
    UnitMechanismConfig,
)
from run_v070_caps_3_5_6_7 import (
    _count_features_4,
    _gen_gen_trials,
    _run_gru_baseline,
    _run_linear_baseline,
    count_params,
    load_k2_v061_profile,
    summarize,
)

PROTOCOL_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE4_GENERALIZATION_PROTOCOL.md"
RESULTS_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE4_GENERALIZATION_RESULTS.json"

DEV_SEEDS = [201, 202, 203, 204, 205]
CONFIRM_SEEDS = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
HIST_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]

# Generalization evaluation order per Phase 4 protocol
OOD_ORDER = ("rate_scale_1_5x", "dropout_30pct", "jitter_4ms")


def _make_cap6_splits(seed: int) -> Tuple[List, List, Dict[str, List]]:
    tr = _gen_gen_trials(np.random.default_rng(seed + 6100), 80, "clean")
    te_id = _gen_gen_trials(np.random.default_rng(seed + 6300), 60, "clean")
    te_jit = _gen_gen_trials(np.random.default_rng(seed + 6400), 60, "jitter_4ms")
    te_drop = _gen_gen_trials(np.random.default_rng(seed + 6500), 60, "dropout_30pct")
    te_rate = _gen_gen_trials(np.random.default_rng(seed + 6600), 60, "rate_scale_1_5x")
    ood_map = {
        "rate_scale_1_5x": te_rate,
        "dropout_30pct": te_drop,
        "jitter_4ms": te_jit,
    }
    return tr, te_id, ood_map


def _augment_training_trials(
    tr: List[Tuple[np.ndarray, int]], seed: int, dt_ms: float = 0.5
) -> List[Tuple[np.ndarray, int]]:
    """Training-only augmentation using strictly tr (zero test leakage)."""
    rng = np.random.default_rng(seed + 9000)
    cue_steps = int(round(25.0 / dt_ms))
    out: List[Tuple[np.ndarray, int]] = list(tr)

    # Pass 2: mild spike thinning (p=0.20) + local timing jitter (+-2.0 ms = +-4 steps)
    pass2: List[Tuple[np.ndarray, int]] = []
    for sp, y in tr:
        T, C = sp.shape
        aug = np.zeros_like(sp)
        ts, cs = np.nonzero(sp > 0.5)
        for t, c in zip(ts, cs):
            if rng.random() >= 0.20:
                shift = int(rng.integers(-4, 5))
                nt = int(np.clip(t + shift, 1, min(T - 2, cue_steps - 1)))
                aug[nt, c] = 1.0
        pass2.append((aug, y))
    rng.shuffle(pass2)
    out.extend(pass2)

    # Pass 3: mild local burst duplication (p=0.35, +-1.5 ms = +-3 steps)
    pass3: List[Tuple[np.ndarray, int]] = []
    for sp, y in tr:
        T, C = sp.shape
        aug = sp.copy()
        ts, cs = np.nonzero(sp > 0.5)
        for t, c in zip(ts, cs):
            if rng.random() < 0.35:
                shift = int(rng.integers(-3, 4))
                if shift == 0:
                    shift = 1
                nt = int(np.clip(t + shift, 1, min(T - 2, cue_steps - 1)))
                aug[nt, c] = 1.0
        pass3.append((aug, y))
    rng.shuffle(pass3)
    out.extend(pass3)
    return out


def _build_cap6_config(
    seed: int,
    *,
    tau_decay_ms: float = 6.0,
    g_bar_nS: float = 55.0,
    num_dendrites: int = 2,
    dendrite_routing: str = "modulo",
    delays_ms: Tuple[float, ...] = (1.0,),
) -> IntegratedNetworkConfig:
    hp = load_k2_v061_profile()["selected_k2_v061_hyperparameters"]
    return IntegratedNetworkConfig(
        num_inputs=4,
        layers=(
            LayerConfig(
                num_columns=1,
                units_per_column=2,
                unit=UnitMechanismConfig(
                    compartmental=True,
                    num_dendrites=num_dendrites,
                    spike_mode="adex",
                    adex_adaptation=True,
                    c_dend_pF=35.0,
                    c_soma_pF=70.0,
                    c_ais_pF=18.0,
                    g_leak_dend_nS=2.0,
                    g_leak_soma_nS=4.0,
                    g_leak_ais_nS=1.0,
                    g_axial_dend_soma_nS=float(hp["g_ds"]),
                    g_axial_soma_ais_nS=float(hp["g_sa"]),
                    v_thresh_ais_mV=-44.0 + float(hp["v_thresh_offset"]),
                    delta_t_ais_mV=float(hp["delta_t"]),
                    a_ais_nS=float(hp["a_ais"]),
                    b_ais_pA=float(hp["b_ais"]),
                    tau_w_ais_ms=float(hp["tau_w"]),
                    t_ref_ms=float(hp["t_ref"]),
                ),
            ),
        ),
        routing=(
            RoutingConnectionConfig(
                src_layer=-1,
                src_column=0,
                dst_layer=0,
                dst_column=0,
                pattern="all_to_all",
                delays_ms=delays_ms,
                plastic=True,
                dendrite_routing=dendrite_routing,
            ),
        ),
        adaptation=AdaptationMechanismConfig(
            stp_enabled=True,
            adex_enabled=True,
            g_bar_nS=g_bar_nS,
            u_baseline=0.35,
            tau_d_ms=150.0,
            tau_f_ms=100.0,
            facilitation_enabled=True,
            tau_decay_ms=tau_decay_ms,
        ),
        plasticity=PlasticityMechanismConfig(
            a5_enabled=True,
            tau_e_ms=120.0,
            eta_base=0.22,
            eta_eff=0.04,
            e_clip=2.0,
            w_min=0.05,
            w_max=2.0,
        ),
        coordination=CoordinationMechanismConfig(op4a_enabled=False, op4b_enabled=False),
        readouts=(
            ReadoutHeadConfig(
                name="cap6_gen",
                mode="spike_count",
                source_layer=0,
                source_columns=(0,),
                num_outputs=2,
                tie_break_membrane=True,
            ),
        ),
        solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"),
        seed=seed,
    )


CANDIDATE_SPECS: Dict[str, Dict[str, Any]] = {
    "B0_Integrated_Core_A5": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 55.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": False,
        "train_augment": False,
        "extra_state": "0",
    },
    "A_TimingTolerant": {
        "kind": "uan",
        "tau_decay_ms": 14.0,
        "g_bar_nS": 35.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": False,
        "train_augment": False,
        "extra_state": "0",
    },
    "B_RedundantRep": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 32.0,
        "num_dendrites": 4,
        "dendrite_routing": "one_per_dendrite",
        "delays_ms": (1.0, 5.0),
        "rate_norm": False,
        "train_augment": False,
        "extra_state": "+8 edge STP/elig states, +2 dendrite states/output",
    },
    "C_RateNorm": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 55.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": True,
        "train_augment": False,
        "extra_state": "1 scalar (r_ref from tr only)",
    },
    "D_TrainAugment": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 55.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": False,
        "train_augment": True,
        "extra_state": "0",
    },
    # Combination candidates (only invoked in dev_comb / confirm / historical if components win)
    "Comb_AC_Timing_RateNorm": {
        "kind": "uan",
        "tau_decay_ms": 14.0,
        "g_bar_nS": 35.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": True,
        "train_augment": False,
        "extra_state": "1 scalar (r_ref from tr only)",
    },
    "Comb_BC_Redundant_RateNorm": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 32.0,
        "num_dendrites": 4,
        "dendrite_routing": "one_per_dendrite",
        "delays_ms": (1.0, 5.0),
        "rate_norm": True,
        "train_augment": False,
        "extra_state": "+8 edge states, +2 dendrite states/output, 1 scalar r_ref",
    },
    "Comb_CD_RateNorm_TrainAugment": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 55.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": True,
        "train_augment": True,
        "extra_state": "1 scalar (r_ref from tr only)",
    },
    "Comb_ABC_Timing_Redundant_RateNorm": {
        "kind": "uan",
        "tau_decay_ms": 14.0,
        "g_bar_nS": 20.0,
        "num_dendrites": 4,
        "dendrite_routing": "one_per_dendrite",
        "delays_ms": (1.0, 5.0),
        "rate_norm": True,
        "train_augment": False,
        "extra_state": "+8 edge states, +2 dendrite states/output, 1 scalar r_ref",
    },
    "Comb_ACD_Timing_RateNorm_Augment": {
        "kind": "uan",
        "tau_decay_ms": 14.0,
        "g_bar_nS": 35.0,
        "num_dendrites": 2,
        "dendrite_routing": "modulo",
        "delays_ms": (1.0,),
        "rate_norm": True,
        "train_augment": True,
        "extra_state": "1 scalar (r_ref from tr only)",
    },
    "Comb_BCD_Redundant_RateNorm_Augment": {
        "kind": "uan",
        "tau_decay_ms": 6.0,
        "g_bar_nS": 32.0,
        "num_dendrites": 4,
        "dendrite_routing": "one_per_dendrite",
        "delays_ms": (1.0, 5.0),
        "rate_norm": True,
        "train_augment": True,
        "extra_state": "+8 edge states, +2 dendrite states/output, 1 scalar r_ref",
    },
    "ParamMatched_Linear_8p": {"kind": "linear", "extra_state": "0"},
    "Conv_GRU_230p": {"kind": "gru_legacy", "extra_state": "6 hidden units"},
    "Conv_GRU_230p_MeanPool_Audited": {"kind": "gru_audited", "extra_state": "6 hidden units (mean-pooled)"},
}


def _run_trial_with_optional_rate_norm(
    net: IntegratedLearningNetwork,
    sp: np.ndarray,
    *,
    target_y: int | None,
    learn: bool,
    r_ref: float | None,
) -> int:
    if r_ref is None:
        return int(net.run_trial(sp, target_y=target_y, learn=learn).pred)
    r_trial = float(sp.sum())
    gain = float(np.clip(r_ref / max(r_trial, 1.0), 0.5, 1.5))
    orig_cfgs = [syn.cfg for syn in net.net.synapses]
    try:
        for syn, base_cfg in zip(net.net.synapses, orig_cfgs):
            syn.cfg = dataclasses.replace(base_cfg, g_bar_nS=base_cfg.g_bar_nS * gain)
        return int(net.run_trial(sp, target_y=target_y, learn=learn).pred)
    finally:
        for syn, base_cfg in zip(net.net.synapses, orig_cfgs):
            syn.cfg = base_cfg


def _run_gru_audited(
    tr, te, seed: int, hidden: int = 6, extra_sets: Dict[str, Any] | None = None,
    epochs: int = 150, lr: float = 0.01,
) -> Dict[str, Any]:
    """Audited GRU baseline: exact same (N, 80, 4) input and 230 params, mean-pooled over time."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    X_tr = np.stack([sp for sp, _ in tr], axis=0).astype(np.float32)
    y_tr = np.asarray([y for _, y in tr], dtype=np.int64)
    X_te = np.stack([sp for sp, _ in te], axis=0).astype(np.float32)
    y_te = np.asarray([y for _, y in te], dtype=np.int64)
    in_dim = X_tr.shape[2]

    class AuditedGRUClf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(in_dim, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.gru(x)
            return self.fc(out.mean(dim=1))

    model = AuditedGRUClf()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    final_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    with torch.no_grad():
        tr_acc = float((model(xt).argmax(dim=1) == yt).float().mean().item())
        acc = float((model(torch.tensor(X_te)).argmax(dim=1) == torch.tensor(y_te)).float().mean().item())
        extras = {}
        if extra_sets:
            for k, ds in extra_sets.items():
                xe = np.stack([sp for sp, _ in ds], axis=0).astype(np.float32)
                ye = np.asarray([y for _, y in ds], dtype=np.int64)
                extras[k] = float((model(torch.tensor(xe)).argmax(dim=1) == torch.tensor(ye)).float().mean().item())

    return {
        "trainable_params": count_params(model),
        "total_params": count_params(model),
        "directed_edges": in_dim * hidden * 3,
        "test_acc": acc,
        "train_acc": tr_acc,
        "final_loss": final_loss,
        "extra_evals": extras,
        "wall_s": time.perf_counter() - t0,
        "device": "cpu (1-thread float32)",
    }


def _eval_one_seed(args: Tuple[str, int]) -> Tuple[int, Dict[str, Any]]:
    cond_name, seed = args
    spec = CANDIDATE_SPECS[cond_name]
    torch.set_num_threads(1)
    tr, te_id, ood_map = _make_cap6_splits(seed)

    if spec["kind"] == "uan":
        t0 = time.perf_counter()
        cfg = _build_cap6_config(
            seed=seed,
            tau_decay_ms=spec["tau_decay_ms"],
            g_bar_nS=spec["g_bar_nS"],
            num_dendrites=spec["num_dendrites"],
            dendrite_routing=spec["dendrite_routing"],
            delays_ms=spec["delays_ms"],
        )
        net = IntegratedLearningNetwork(cfg, device="cpu")
        r_ref = float(np.mean([float(sp.sum()) for sp, _ in tr])) if spec["rate_norm"] else None
        train_stream = _augment_training_trials(tr, seed) if spec["train_augment"] else tr

        for sp, y in train_stream:
            _run_trial_with_optional_rate_norm(net, sp, target_y=y, learn=True, r_ref=r_ref)

        id_acc = sum(
            1 for sp, y in te_id
            if _run_trial_with_optional_rate_norm(net, sp, target_y=None, learn=False, r_ref=r_ref) == y
        ) / len(te_id)

        ood_accs = {}
        for k in OOD_ORDER:
            ds = ood_map[k]
            ood_accs[k] = sum(
                1 for sp, y in ds
                if _run_trial_with_optional_rate_norm(net, sp, target_y=None, learn=False, r_ref=r_ref) == y
            ) / len(ds)

        mean_ood = float(np.mean([ood_accs[k] for k in OOD_ORDER]))
        acct = net.accounting().to_dict()
        return seed, {
            "trainable_params": acct["trainable_parameters"],
            "total_params": acct["total_parameters"],
            "directed_edges": acct["directed_edges"],
            "extra_state": spec["extra_state"],
            "r_ref": r_ref,
            "train_trials_presented": len(train_stream),
            "id_acc": float(id_acc),
            "ood_by_regime": ood_accs,
            "mean_ood_acc": mean_ood,
            "degradation_gap": float(id_acc - mean_ood),
            "wall_s": time.perf_counter() - t0,
            "device": "cpu (1-thread float64)",
        }

    if spec["kind"] == "linear":
        r = _run_linear_baseline(tr, te_id, seed, _count_features_4, extra_sets=ood_map)
    elif spec["kind"] == "gru_legacy":
        r = _run_gru_baseline(tr, te_id, seed, hidden=6, extra_sets=ood_map)
    elif spec["kind"] == "gru_audited":
        r = _run_gru_audited(tr, te_id, seed, hidden=6, extra_sets=ood_map)
    else:
        raise ValueError(f"Unknown kind: {spec['kind']}")

    ood_accs = {k: float(r["extra_evals"][k]) for k in OOD_ORDER}
    mean_ood = float(np.mean([ood_accs[k] for k in OOD_ORDER]))
    rec = {
        "trainable_params": r["trainable_params"],
        "total_params": r["total_params"],
        "directed_edges": r["directed_edges"],
        "extra_state": spec["extra_state"],
        "id_acc": float(r["test_acc"]),
        "ood_by_regime": ood_accs,
        "mean_ood_acc": mean_ood,
        "degradation_gap": float(r["test_acc"] - mean_ood),
        "wall_s": float(r["wall_s"]),
        "device": r["device"],
    }
    if "final_loss" in r:
        rec["final_loss"] = r["final_loss"]
        rec["train_acc"] = r["train_acc"]
    return seed, rec


def _summarize_condition(per_seed: Dict[str, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    ex0 = per_seed[str(seeds[0])]
    id_vals = [per_seed[str(s)]["id_acc"] for s in seeds]
    ood_vals = [per_seed[str(s)]["mean_ood_acc"] for s in seeds]
    gap_vals = [per_seed[str(s)]["degradation_gap"] for s in seeds]
    out: Dict[str, Any] = {
        "trainable_params": ex0["trainable_params"],
        "total_params": ex0["total_params"],
        "directed_edges": ex0["directed_edges"],
        "extra_state": ex0["extra_state"],
        "id_acc": summarize(id_vals),
        "ood_rate_scale_1_5x": summarize([per_seed[str(s)]["ood_by_regime"]["rate_scale_1_5x"] for s in seeds]),
        "ood_dropout_30pct": summarize([per_seed[str(s)]["ood_by_regime"]["dropout_30pct"] for s in seeds]),
        "ood_jitter_4ms": summarize([per_seed[str(s)]["ood_by_regime"]["jitter_4ms"] for s in seeds]),
        "mean_ood_acc": summarize(ood_vals),
        "degradation_gap": summarize(gap_vals),
        "seeds_ood_ge_080": int(sum(1 for v in ood_vals if v >= 0.80)),
        "total_wall_s": float(sum(per_seed[str(s)]["wall_s"] for s in seeds)),
        "device": ex0["device"],
        "per_seed": per_seed,
    }
    return out


def run_gru_audit_diagnostic() -> Dict[str, Any]:
    """Detailed seed-101 diagnostic explaining why Conv_GRU_230p stalled at 0.5000."""
    tr, te_id, ood_map = _make_cap6_splits(101)
    X_tr = np.stack([sp for sp, _ in tr], axis=0).astype(np.float32)
    y_tr = np.asarray([y for _, y in tr], dtype=np.int64)
    X_te = np.stack([sp for sp, _ in te_id], axis=0).astype(np.float32)
    y_te = np.asarray([y for _, y in te_id], dtype=np.int64)

    def trace(pool_mode: str, epochs: int, lr: float) -> Dict[str, Any]:
        torch.set_num_threads(1)
        torch.manual_seed(101)
        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gru = nn.GRU(4, 6, batch_first=True)
                self.fc = nn.Linear(6, 2)
            def forward(self, x: torch.Tensor):
                out, h = self.gru(x)
                feat = out.mean(dim=1) if pool_mode == "mean" else h[-1]
                return self.fc(feat), out
        m = _M()
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
        xte, yte = torch.tensor(X_te), torch.tensor(y_te)
        curve = []
        milestones = {1, 10, 20, 35, 50, 100, 150, epochs}
        for ep in range(1, epochs + 1):
            opt.zero_grad()
            logits, out = m(xt)
            loss = loss_fn(logits, yt)
            loss.backward()
            gnorm = float(sum(p.grad.norm().item() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5)
            opt.step()
            if ep in milestones:
                with torch.no_grad():
                    lo_tr, out_tr = m(xt)
                    lo_te, _ = m(xte)
                    tr_acc = float((lo_tr.argmax(1) == yt).float().mean().item())
                    te_acc = float((lo_te.argmax(1) == yte).float().mean().item())
                    h_cue = out_tr[:, 45, :]
                    h_end = out_tr[:, 79, :]
                    d_cue = float((h_cue[yt == 0].mean(0) - h_cue[yt == 1].mean(0)).norm().item())
                    d_end = float((h_end[yt == 0].mean(0) - h_end[yt == 1].mean(0)).norm().item())
                    curve.append({
                        "epoch": ep,
                        "loss": round(float(loss.item()), 6),
                        "grad_norm": round(gnorm, 6),
                        "train_acc": round(tr_acc, 4),
                        "id_test_acc": round(te_acc, 4),
                        "hidden_class_sep_step45": round(d_cue, 6),
                        "hidden_class_sep_step79": round(d_end, 6),
                    })
        return {"pool_mode": pool_mode, "epochs": epochs, "lr": lr, "params": count_params(m), "curve": curve}

    return {
        "seed": 101,
        "input_shape": list(X_tr.shape),
        "mean_spikes_per_trial": float(X_tr.sum(axis=(1, 2)).mean()),
        "spikes_in_steps_50_to_79": float(X_tr[:, 50:, :].sum()),
        "trailing_zero_steps": 30,
        "legacy_h_last_35ep_lr003": trace("last", 35, 0.03),
        "legacy_h_last_300ep_lr0005": trace("last", 300, 0.005),
        "audited_meanpool_150ep_lr001": trace("mean", 150, 0.01),
    }


def _load_or_init_results() -> Dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    proto_sha = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    return {
        "phase": "v0.8.0_phase4_generalization_and_gru_audit",
        "protocol_file": "docs/validation/V0_8_0_PHASE4_GENERALIZATION_PROTOCOL.md",
        "protocol_sha256": proto_sha,
        "precision_mode": "cpu_float64 (UAN) / cpu_float32 (PyTorch baselines on same CPU)",
        "frozen_threshold": "mean_ood_acc >= 0.80 AND degradation_gap <= ParamMatched_Linear_8p degradation_gap",
        "ood_order": list(OOD_ORDER),
        "stages": {},
    }


def _save_results(data: Dict[str, Any]) -> None:
    RESULTS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_stage(stage_name: str, seeds: List[int], candidates: List[str], workers: int, force: bool = False) -> None:
    data = _load_or_init_results()
    st = data["stages"].setdefault(stage_name, {"seeds": seeds, "conditions": {}})
    st["seeds"] = seeds

    for cond in candidates:
        if (not force) and cond in st["conditions"]:
            c = st["conditions"][cond]
            print(
                f"[{stage_name}] SKIP {cond} (cached): ID={c['id_acc']['mean']:.4f} "
                f"rate={c['ood_rate_scale_1_5x']['mean']:.4f} drop={c['ood_dropout_30pct']['mean']:.4f} "
                f"jit={c['ood_jitter_4ms']['mean']:.4f} meanOOD={c['mean_ood_acc']['mean']:.4f} "
                f"gap={c['degradation_gap']['mean']:.4f}",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        print(f"[{stage_name}] START {cond} ({len(seeds)} seeds, workers={workers})...", flush=True)
        per_seed: Dict[str, Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for s, rec in ex.map(_eval_one_seed, [(cond, s) for s in seeds]):
                per_seed[str(s)] = rec
        summary = _summarize_condition(per_seed, seeds)
        st["conditions"][cond] = summary
        _save_results(data)
        wall = time.perf_counter() - t0
        print(
            f"[{stage_name}] DONE  {cond} ({wall:.1f}s): ID={summary['id_acc']['mean']:.4f} "
            f"rate={summary['ood_rate_scale_1_5x']['mean']:.4f} drop={summary['ood_dropout_30pct']['mean']:.4f} "
            f"jit={summary['ood_jitter_4ms']['mean']:.4f} meanOOD={summary['mean_ood_acc']['mean']:.4f} "
            f"gap={summary['degradation_gap']['mean']:.4f}",
            flush=True,
        )

    if stage_name == "historical" and (force or "gru_audit_diagnostic" not in data):
        print("[historical] Running detailed GRU audit diagnostic...", flush=True)
        data["gru_audit_diagnostic"] = run_gru_audit_diagnostic()
        _save_results(data)
        print("[historical] Saved GRU audit diagnostic.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dev", "dev_comb", "confirm", "historical"])
    ap.add_argument("--candidates", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage == "dev":
        seeds = DEV_SEEDS
        cands = args.candidates or [
            "ParamMatched_Linear_8p",
            "Conv_GRU_230p",
            "Conv_GRU_230p_MeanPool_Audited",
            "B0_Integrated_Core_A5",
            "A_TimingTolerant",
            "B_RedundantRep",
            "C_RateNorm",
            "D_TrainAugment",
        ]
    elif args.stage == "dev_comb":
        seeds = DEV_SEEDS
        if not args.candidates:
            raise ValueError("--candidates required for dev_comb")
        cands = args.candidates
    elif args.stage == "confirm":
        seeds = CONFIRM_SEEDS
        if not args.candidates:
            raise ValueError("--candidates required for confirm")
        cands = args.candidates
    elif args.stage == "historical":
        seeds = HIST_SEEDS
        if not args.candidates:
            raise ValueError("--candidates required for historical")
        cands = args.candidates
    else:
        raise ValueError(args.stage)

    run_stage(args.stage, seeds, cands, workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
