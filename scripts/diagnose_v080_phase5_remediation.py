"""Comprehensive Read-Only Remediation Diagnostic (WP1, WP2, WP3) on Dev Seed 601.

Never touches confirmation seeds (701..710). Modifies no source code or frozen protocol.
Collects:
  WP1: H3 raw feature distributions, gradient/update norms, weight/bias trajectories,
       per-class training loss & pred balance, update counts, pre-training feature
       discriminability (linear vs nonlinear diagnostic probe, with param accounting).
  WP2: Per-trial input events, dendritic voltage trajectories, peak, time-to-peak,
       duration above -55/-45 mV, integrated depolarization, soma/AIS trajectories,
       AIS spike counts/timings, synaptic conductance & STP (u, x), and subthreshold-only
       information decoding across peak / time-to-peak / duration / integral / two-window.
  WP3: U6 routing logits & probabilities over training, routing gradient norms,
       per-branch activation variance across dendrites, and downstream sensitivity check.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    NUM_CHANNELS,
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)


def linear_probe_cv(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> float:
    """Centered ridge-regularized linear probe trained strictly on training split."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    # Add bias column
    A = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    At = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    t = 2.0 * y_tr - 1.0
    reg = 1e-2 * np.eye(A.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(A.T @ A + reg, A.T @ t)
    preds = (At @ w >= 0.0).astype(int)
    return float(np.mean(preds == y_te))


def mlp_diagnostic_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, seed: int = 601) -> Tuple[float, int]:
    """Nonlinear diagnostic 1-hidden-layer MLP probe (8 hidden units) with full param count."""
    torch.manual_seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    xt = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    xe = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    ye = torch.tensor(y_te, dtype=torch.long)
    d = X_tr.shape[1]
    h = 8
    model = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, 2))
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=2e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(150):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((model(xe).argmax(dim=-1) == ye).float().mean().item())
    return acc, n_params


def trace_trial_full(net: Phase5TransferNetwork, ex) -> Dict[str, Any]:
    """Run one trial read-only (learn=False) and record full WP2 biophysical trajectories."""
    net.core.reset_trial_state()
    T = ex.spikes.shape[0]
    mid = T // 2
    split35 = int(round(35.0 / DT_MS))
    c_net = net.core.net
    out_ids = list(net.core.column_neuron_ids[(0, 0)][: net.num_out])
    in_ids = list(net.core.input_neuron_ids)
    pulse_t = torch.tensor([[net.core.config.input_current_pA]], dtype=net.dtype, device=net.device)

    v_dend_traj = np.zeros((T, net.num_out, net.K), dtype=np.float64)
    v_soma_traj = np.zeros((T, net.num_out), dtype=np.float64)
    v_ais_traj = np.zeros((T, net.num_out), dtype=np.float64)
    ais_spikes = np.zeros((T, net.num_out), dtype=np.float64)
    soma_idxs = [c_net.neurons[nid].soma_idx for nid in out_ids]
    ais_idxs = [c_net.neurons[nid].spike_idx for nid in out_ids]

    g_ampa_max = 0.0
    stp_u_end = []
    stp_x_end = []

    for t_idx in range(T):
        i_ext = {}
        row = ex.spikes[t_idx]
        for ch in range(NUM_CHANNELS):
            if row[ch] > 0.5:
                i_ext[in_ids[net.channel_perm[ch]]] = pulse_t
        outs = c_net.step(i_ext_by_neuron=i_ext, modulator_delta=0.0, dt_ms=DT_MS)
        for ui, nid in enumerate(out_ids):
            o = outs[nid]
            v_np = o.v_mV[0].detach().cpu().numpy()
            v_dend_traj[t_idx, ui] = v_np[: net.K]
            v_soma_traj[t_idx, ui] = v_np[soma_idxs[ui]]
            v_ais_traj[t_idx, ui] = v_np[ais_idxs[ui]]
            ais_spikes[t_idx, ui] = float(o.spikes[0].item())
        for syn in c_net.synapses:
            if hasattr(syn, "g_ampa"):
                g_ampa_max = max(g_ampa_max, float(syn.g_ampa.max().item()))

    for syn in c_net.synapses:
        if hasattr(syn, "u"):
            stp_u_end.append(float(syn.u.mean().item()))
        if hasattr(syn, "x"):
            stp_x_end.append(float(syn.x.mean().item()))

    early_c = ais_spikes[:mid].sum(axis=0)
    late_c = ais_spikes[mid:].sum(axis=0)
    counts = early_c + late_c
    v_soma_max = v_soma_traj.max(axis=0)
    v_dend_max = v_dend_traj.max(axis=0)
    t_peak_dend = v_dend_traj.argmax(axis=0) * DT_MS  # ms
    dur_m55 = (v_dend_traj > -55.0).sum(axis=0) * DT_MS
    dur_m45 = (v_dend_traj > -45.0).sum(axis=0) * DT_MS
    integ_dend = np.maximum(0.0, v_dend_traj - (-71.0)).sum(axis=0) * DT_MS / 1000.0
    v_dend_early = v_dend_traj[:split35].max(axis=0)
    v_dend_late = v_dend_traj[split35:].max(axis=0)

    feat_orig = net._build_readout_features(counts, early_c, late_c, v_soma_max, v_dend_max)
    spk_times = [np.where(ais_spikes[:, ui] > 0.5)[0] * DT_MS for ui in range(net.num_out)]

    return {
        "label": int(ex.label),
        "in_events_total": int(ex.spikes.sum()),
        "in_events_per_ch": ex.spikes.sum(axis=0).tolist(),
        "counts": counts,
        "ais_silent": bool(counts.sum() == 0),
        "first_spike_ms": [float(st[0]) if len(st) > 0 else None for st in spk_times],
        "v_soma_max": v_soma_max,
        "v_ais_max": v_ais_traj.max(axis=0),
        "v_dend_max": v_dend_max,
        "t_peak_dend": t_peak_dend,
        "dur_m55": dur_m55,
        "dur_m45": dur_m45,
        "integ_dend": integ_dend,
        "v_dend_early": v_dend_early,
        "v_dend_late": v_dend_late,
        "g_ampa_max": g_ampa_max,
        "stp_u_mean": float(np.mean(stp_u_end)) if stp_u_end else 0.0,
        "stp_x_mean": float(np.mean(stp_x_end)) if stp_x_end else 0.0,
        "feat_orig": feat_orig,
    }


def run_wp1_wp2_case(pair_id: str, cand_name: str, readout_mode: str, seed: int = 601) -> Dict[str, Any]:
    assert 601 <= seed <= 605
    sb = SeedBundle.from_sweep_seed(seed)
    ds = generate_pair_dataset(pair_id, sb)
    cfg = Phase5Config(
        name=cand_name,
        routing_mode="fixed_one_per_dendrite",
        readout_mode=readout_mode,
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cpu_float64",
    )
    net = Phase5TransferNetwork(cfg, sb.model_init_seed)

    # 1) Pre-training feature collection on Task A (train & test) for WP1 & WP2
    tr_a = [trace_trial_full(net, ex) for ex in ds["train_a"]]
    te_a = [trace_trial_full(net, ex) for ex in ds["test_a"]]

    def pack_probes(tr_list, te_list) -> Dict[str, Any]:
        y_tr = np.array([t["label"] for t in tr_list])
        y_te = np.array([t["label"] for t in te_list])
        reps = {
            "orig_h3_feat": (
                np.vstack([t["feat_orig"] for t in tr_list]),
                np.vstack([t["feat_orig"] for t in te_list]),
            ),
            "dend_peak_only": (
                np.vstack([t["v_dend_max"].reshape(-1) for t in tr_list]),
                np.vstack([t["v_dend_max"].reshape(-1) for t in te_list]),
            ),
            "dend_t_peak": (
                np.vstack([t["t_peak_dend"].reshape(-1) for t in tr_list]),
                np.vstack([t["t_peak_dend"].reshape(-1) for t in te_list]),
            ),
            "dend_dur_m55": (
                np.vstack([t["dur_m55"].reshape(-1) for t in tr_list]),
                np.vstack([t["dur_m55"].reshape(-1) for t in te_list]),
            ),
            "dend_integ": (
                np.vstack([t["integ_dend"].reshape(-1) for t in tr_list]),
                np.vstack([t["integ_dend"].reshape(-1) for t in te_list]),
            ),
            "dend_two_window": (
                np.vstack([np.concatenate([t["v_dend_early"].reshape(-1), t["v_dend_late"].reshape(-1)]) for t in tr_list]),
                np.vstack([np.concatenate([t["v_dend_early"].reshape(-1), t["v_dend_late"].reshape(-1)]) for t in te_list]),
            ),
        }
        res = {}
        for rname, (xtr, xte) in reps.items():
            lin_acc = linear_probe_cv(xtr, y_tr, xte, y_te)
            mlp_acc, mlp_p = mlp_diagnostic_probe(xtr, y_tr, xte, y_te, seed=seed)
            # Subthreshold-only test accuracy (AIS silent trials in test set)
            sil_mask = np.array([t["ais_silent"] for t in te_list])
            if sil_mask.sum() >= 6 and len(np.unique(y_te[sil_mask])) == 2:
                sil_lin = linear_probe_cv(xtr, y_tr, xte[sil_mask], y_te[sil_mask])
            else:
                sil_lin = None
            res[rname] = {
                "dim": int(xtr.shape[1]),
                "linear_probe_acc": round(lin_acc, 4),
                "mlp_diag_acc": round(mlp_acc, 4),
                "mlp_diag_params": int(mlp_p),
                "subthreshold_only_linear_acc": round(sil_lin, 4) if sil_lin is not None else None,
            }
        return res

    X_orig_tr = np.vstack([t["feat_orig"] for t in tr_a])
    feat_stats = {
        "mean_min_max": [float(X_orig_tr.mean(0).min()), float(X_orig_tr.mean(0).max())],
        "std_min_max": [float(X_orig_tr.std(0).min()), float(X_orig_tr.std(0).max())],
        "val_min_max": [float(X_orig_tr.min()), float(X_orig_tr.max())],
        "mean_l2_norm_sq": float(np.mean(np.sum(X_orig_tr ** 2, axis=1))),
    }
    pre_probes_a = pack_probes(tr_a, te_a)

    # WP2 biophysical summary on Task A test
    wp2_summary_a = {
        "n_test": len(te_a),
        "frac_ais_silent": float(np.mean([t["ais_silent"] for t in te_a])),
        "mean_in_events": float(np.mean([t["in_events_total"] for t in te_a])),
        "mean_v_dend_max_mV": float(np.mean([t["v_dend_max"].mean() for t in te_a])),
        "mean_v_soma_max_mV": float(np.mean([t["v_soma_max"].mean() for t in te_a])),
        "mean_v_ais_max_mV": float(np.mean([t["v_ais_max"].mean() for t in te_a])),
        "mean_t_peak_dend_ms": float(np.mean([t["t_peak_dend"].mean() for t in te_a])),
        "mean_dur_m55_ms": float(np.mean([t["dur_m55"].mean() for t in te_a])),
        "mean_dur_m45_ms": float(np.mean([t["dur_m45"].mean() for t in te_a])),
        "mean_g_ampa_max_nS": float(np.mean([t["g_ampa_max"] for t in te_a])),
        "mean_stp_u_end": float(np.mean([t["stp_u_mean"] for t in te_a])),
        "mean_stp_x_end": float(np.mean([t["stp_x_mean"] for t in te_a])),
    }

    # 2) Track WP1 online readout training trajectory on Task A (60 trials)
    w_norms = [float(np.linalg.norm(net.ro_W))]
    b_vals = [net.ro_b.tolist()]
    dw_norms = []
    db_norms = []
    loss_c0, loss_c1 = [], []
    preds_tr = []
    n_updates = 0
    for ex in ds["train_a"]:
        w_prev = net.ro_W.copy()
        b_prev = net.ro_b.copy()
        res = net.run_trial(ex, learn=True, freeze_shared=False, use_oracle_context=True)
        preds_tr.append(res["pred"])
        dw = float(np.linalg.norm(net.ro_W - w_prev))
        db = float(np.linalg.norm(net.ro_b - b_prev))
        if dw > 0 or db > 0:
            n_updates += 1
        dw_norms.append(dw)
        db_norms.append(db)
        w_norms.append(float(np.linalg.norm(net.ro_W)))
        b_vals.append(net.ro_b.tolist())
        # Approx proxy loss via correctness
        (loss_c0 if ex.label == 0 else loss_c1).append(1 - res["correct"])

    # Also trace Task B pre-probes after Task A training
    tr_b = [trace_trial_full(net, ex) for ex in ds["train_b"]]
    te_b = [trace_trial_full(net, ex) for ex in ds["test_b"]]
    pre_probes_b = pack_probes(tr_b, te_b)

    return {
        "pair": pair_id,
        "candidate": cand_name,
        "seed": seed,
        "wp1_feat_stats_a": feat_stats,
        "wp1_pre_probes_a": pre_probes_a,
        "wp1_pre_probes_b": pre_probes_b,
        "wp1_train_a_traj": {
            "n_updates": n_updates,
            "w_norm_start_mid_end": [round(w_norms[0], 4), round(w_norms[30], 4), round(w_norms[-1], 4)],
            "b_end": np.round(b_vals[-1], 4).tolist(),
            "dw_norm_mean_max": [round(float(np.mean(dw_norms)), 4), round(float(np.max(dw_norms)), 4)],
            "db_norm_mean_max": [round(float(np.mean(db_norms)), 4), round(float(np.max(db_norms)), 4)],
            "train_err_c0": round(float(np.mean(loss_c0)), 4),
            "train_err_c1": round(float(np.mean(loss_c1)), 4),
            "train_pred_0_1": [int(sum(1 for p in preds_tr if p == 0)), int(sum(1 for p in preds_tr if p == 1))],
        },
        "wp2_biophysical_a": wp2_summary_a,
    }


def run_wp3_u6_case(pair_id: str, seed: int = 601) -> Dict[str, Any]:
    """WP3 read-only diagnostic of U6 learned-routing symmetry and gradients."""
    assert 601 <= seed <= 605
    sb = SeedBundle.from_sweep_seed(seed)
    ds = generate_pair_dataset(pair_id, sb)
    cfg = Phase5Config(
        name="U6_LearnedK4_H3_BranchSpecific",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cpu_float64",
    )
    net = Phase5TransferNetwork(cfg, sb.model_init_seed)

    # Check pre-training branch symmetry on first 5 trials
    branch_stds = []
    for ex in ds["train_a"][:5]:
        t = trace_trial_full(net, ex)
        # Std across K=4 dendrites for each output neuron
        branch_stds.append(float(t["v_dend_max"].std(axis=1).mean()))

    # Track routing logits & step changes across 60 Task A trials
    entropies = [net.route_entropy()]
    d_logit_norms = []
    d_logit_maxabs = []
    for ex in ds["train_a"]:
        l_prev = net.routing_logits.copy()
        net.run_trial(ex, learn=True, freeze_shared=False, use_oracle_context=True)
        dl = net.routing_logits - l_prev
        d_logit_norms.append(float(np.linalg.norm(dl)))
        d_logit_maxabs.append(float(np.max(np.abs(dl))))
        entropies.append(net.route_entropy())

    p_after_a = net.routing_distribution()

    # Downstream sensitivity check: perturb routing_logits[0, 0] += 2.0 on trial 0
    t_unpert = trace_trial_full(net, ds["test_a"][0])
    net.routing_logits[0, 0] += 2.0
    t_pert = trace_trial_full(net, ds["test_a"][0])
    dend_delta = float(np.max(np.abs(t_pert["v_dend_max"] - t_unpert["v_dend_max"])))

    return {
        "pair": pair_id,
        "seed": seed,
        "init_branch_vdend_std_across_K": float(np.mean(branch_stds)),
        "entropy_start_mid_end": [round(entropies[0], 6), round(entropies[30], 6), round(entropies[-1], 6)],
        "d_logit_norm_mean_max": [float(np.mean(d_logit_norms)), float(np.max(d_logit_norms))],
        "d_logit_maxabs_max": float(np.max(d_logit_maxabs)),
        "p_after_a_min_max": [float(p_after_a.min()), float(p_after_a.max())],
        "downstream_sensitivity_vdend_mV_for_dlogit2": round(dend_delta, 4),
    }


def main() -> None:
    wp12_args = [
        ("P1_NonlinearXOR_TemporalShift", "U3_FixedK4_H3_BranchConcat", "H3_branch_concat", 601),
        ("P2_Cap7_PartialConflict_Reuse", "U3_FixedK4_H3_BranchConcat", "H3_branch_concat", 601),
        ("P3_TemporalSequence_OrderTransfer", "U3_FixedK4_H3_BranchConcat", "H3_branch_concat", 601),
        ("P2_Cap7_PartialConflict_Reuse", "U2_FixedK4_H3_Shared", "H3_shared_linear", 601),
    ]
    wp3_args = [
        ("P1_NonlinearXOR_TemporalShift", 601),
        ("P2_Cap7_PartialConflict_Reuse", 601),
        ("P3_TemporalSequence_OrderTransfer", 601),
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        f12 = [pool.submit(run_wp1_wp2_case, *a) for a in wp12_args]
        f3 = [pool.submit(run_wp3_u6_case, *a) for a in wp3_args]
        res12 = [f.result() for f in f12]
        res3 = [f.result() for f in f3]

    out = {"wp1_wp2": res12, "wp3_u6": res3}
    out_path = Path("docs/validation/V0_8_0_PHASE5_REMEDIATION_DIAGNOSTICS.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
