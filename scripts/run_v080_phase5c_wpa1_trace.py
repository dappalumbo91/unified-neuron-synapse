"""Phase 5C Work Package A1: Full Signal-Path Trace on P3H_Dev_L1 (and Original P3).

Traces U4 (A_U4_Ref) vs U6/dCaAP (B_U6_Ref, G, H) across four separate layers:
  1. Input integration (input spikes, timestamps, presynaptic firing, g_ampa/g_nmda, STP u/x)
  2. Dendritic response (v_dend trajectory, peak, t_peak, duration, dCaAP gate/current/regime)
  3. Neuronal output (v_soma_max, v_ais_max, early/late/total AIS spikes)
  4. Readout decoding (raw_feat delivered to readout, offline linear-probe ceiling vs online UAN acc)

Checkpoints full JSON to docs/validation/V0_8_0_PHASE5C_WPA1_TRACE.json.
Development-only (seeds 811-815); confirmation seeds 901-910 remain LOCKED.
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from unified_neuron_synapse.compartments.nonlinearities import dendritic_active_current
from unified_neuron_synapse.network.phase5_transfer import (
    DT_MS,
    DURATION_MS,
    NUM_CHANNELS,
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    TrialExample,
    generate_pair_dataset,
)
from scripts.run_v080_phase5c_dev import build_phase5c_configs

OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPA1_TRACE.json")
SEEDS = [811, 812, 813]


def _linear_probe_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> float:
    """Closed-form L2-regularized linear probe (ridge classifier) for pure information-content ceiling."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Ztr = (X_tr - mu) / sd
    Zte = (X_te - mu) / sd
    Ztr_b = np.hstack([Ztr, np.ones((len(Ztr), 1))])
    Zte_b = np.hstack([Zte, np.ones((len(Zte), 1))])
    t = 2.0 * y_tr - 1.0
    reg = 1.0 * np.eye(Ztr_b.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Ztr_b.T @ Ztr_b + reg, Ztr_b.T @ t)
    preds = (Zte_b @ w >= 0.0).astype(int)
    return float(np.mean(preds == y_te))


def _trace_trial(model: Phase5TransferNetwork, ex: TrialExample) -> Dict[str, Any]:
    """Run one trial with step-by-step instrumentation without modifying model state."""
    model.core.reset_trial_state()
    net = model.core.net
    dev = model.device
    td = model.dtype
    T = ex.spikes.shape[0]
    mid = T // 2
    split35 = int(round(35.0 / DT_MS))

    pre_c_vec = None
    if model.ctx_routing_logits is not None or model.w_ctx is not None:
        oracle_ctx = ex.context_id if ex.context_id >= 0 else None
        pre_c_vec, _ = model.infer_context_state(ex.spikes, oracle_context=oracle_ctx)
    route_p = model.routing_distribution(pre_c_vec) if model.routing_logits is not None else None
    saved_w = None
    if route_p is not None or model.w_slow is not None:
        saved_w = [float(s.w.item()) for s in net.synapses]
        base_w = model.effective_base_weights(pre_c_vec) if model.w_slow is not None else saved_w
        for ei, item in enumerate(model._edge_ch_dend):
            if route_p is not None and item is not None:
                ch, d_idx = item
                w_eff = float(base_w[ei]) * (model.K * float(route_p[ch, d_idx]))
                net.synapses[ei].set_weights(torch.tensor([w_eff], dtype=td, device=dev))
            elif model.w_slow is not None:
                net.synapses[ei].set_weights(torch.tensor([float(base_w[ei])], dtype=td, device=dev))

    out_ids = list(model.core.column_neuron_ids[(0, 0)][: model.num_out])
    in_ids = list(model.core.input_neuron_ids)
    pulse_t = torch.tensor([[model.core.config.input_current_pA]], dtype=td, device=dev)
    soma_idxs = [net.neurons[nid].soma_idx for nid in out_ids]
    ais_idxs = [net.neurons[nid].soma_idx + 1 for nid in out_ids]
    ncfg = net.neurons[out_ids[0]].cfg

    # Trace buffers
    pre_spk_counts = np.zeros((NUM_CHANNELS,), dtype=np.float64)
    g_ampa_trace = np.zeros((T,), dtype=np.float64)
    g_nmda_trace = np.zeros((T,), dtype=np.float64)
    stp_u_trace = np.zeros((T,), dtype=np.float64)
    stp_x_trace = np.zeros((T,), dtype=np.float64)

    vd_trace = np.zeros((T, model.num_out, model.K), dtype=np.float64)
    vs_trace = np.zeros((T, model.num_out), dtype=np.float64)
    vais_trace = np.zeros((T, model.num_out), dtype=np.float64)
    dcaap_i_trace = np.zeros((T, model.num_out, model.K), dtype=np.float64)
    early_counts = np.zeros((model.num_out,), dtype=np.float64)
    late_counts = np.zeros((model.num_out,), dtype=np.float64)

    for t_idx in range(T):
        i_ext_map = {}
        row = ex.spikes[t_idx]
        for ch in range(NUM_CHANNELS):
            if row[ch] > 0.5:
                i_ext_map[in_ids[model.channel_perm[ch]]] = pulse_t
        outs = net.step(i_ext_by_neuron=i_ext_map, modulator_delta=0.0, dt_ms=DT_MS)

        for ch in range(NUM_CHANNELS):
            pre_spk_counts[ch] += float(outs[in_ids[model.channel_perm[ch]]].spikes[0].item())

        # Synaptic conductance & STP averages across input->out synapses
        ga_list, gn_list, u_list, x_list = [], [], [], []
        for syn in net.synapses:
            if hasattr(syn, "g_ampa") and syn.g_ampa is not None:
                ga_list.append(float(syn.g_ampa.mean().item()))
            if hasattr(syn, "g_nmda") and syn.g_nmda is not None:
                gn_list.append(float(syn.g_nmda.mean().item()))
            if hasattr(syn, "stp") and syn.stp is not None:
                u_list.append(float(syn.stp.u.mean().item()))
                x_list.append(float(syn.stp.x.mean().item()))
        if ga_list:
            g_ampa_trace[t_idx] = float(np.mean(ga_list))
        if gn_list:
            g_nmda_trace[t_idx] = float(np.mean(gn_list))
        if u_list:
            stp_u_trace[t_idx] = float(np.mean(u_list))
        if x_list:
            stp_x_trace[t_idx] = float(np.mean(x_list))

        for ui, nid in enumerate(out_ids):
            o = outs[nid]
            spk = float(o.spikes[0].item())
            if t_idx < mid:
                early_counts[ui] += spk
            else:
                late_counts[ui] += spk
            vd_t = o.v_mV[0, : model.K]
            vd_trace[t_idx, ui] = vd_t.detach().cpu().numpy()
            vs_trace[t_idx, ui] = float(o.v_mV[0, soma_idxs[ui]].item())
            vais_trace[t_idx, ui] = float(o.v_mV[0, ais_idxs[ui]].item())
            i_act = dendritic_active_current(vd_t, ncfg)
            dcaap_i_trace[t_idx, ui] = (-i_act).detach().cpu().numpy()  # positive = inward depolarizing pA

    if saved_w is not None:
        for ei, w_orig in enumerate(saved_w):
            net.synapses[ei].set_weights(torch.tensor([w_orig], dtype=td, device=dev))

    # Build exact readout features
    counts = early_counts + late_counts
    v_soma_max = vs_trace.max(axis=0)
    v_dend_max = vd_trace.max(axis=0)
    t_peak_idx = vd_trace.argmax(axis=0)
    t_peak_ms = t_peak_idx * DT_MS
    dur_m55_ms = (vd_trace > -55.0).sum(axis=0) * DT_MS
    dur_thresh_ms = (vd_trace > ncfg.dcaap_v_thresh_mV).sum(axis=0) * DT_MS
    vd_early = vd_trace[:split35].max(axis=0)
    vd_late = vd_trace[split35:].max(axis=0)
    raw_feat = model._build_readout_features(
        counts, early_counts, late_counts, v_soma_max, v_dend_max,
        t_peak_dend=t_peak_ms, dur_m55=dur_m55_ms,
        v_dend_early=vd_early, v_dend_late=vd_late,
    )

    # dCaAP regime diagnostics
    above_th = vd_trace > ncfg.dcaap_v_thresh_mV
    in_asc = (vd_trace > ncfg.dcaap_v_thresh_mV) & (vd_trace <= ncfg.dcaap_v_thresh_mV + ncfg.dcaap_v_width_mV)
    in_desc = vd_trace > (ncfg.dcaap_v_thresh_mV + ncfg.dcaap_v_width_mV)

    # Fine-grained 8-bin dendritic trajectory feature (10ms bins) for upper-bound dendritic information probe
    n_bins = 8
    bin_len = T // n_bins
    vd_8bin = np.stack([vd_trace[b * bin_len : (b + 1) * bin_len].mean(axis=0) for b in range(n_bins)], axis=0).reshape(-1)
    # Input 2-window & 8-bin features
    in_2win = np.concatenate([ex.spikes[:split35].sum(axis=0), ex.spikes[split35:].sum(axis=0)])
    in_8bin = np.stack([ex.spikes[b * bin_len : (b + 1) * bin_len].sum(axis=0) for b in range(n_bins)], axis=0).reshape(-1)
    # Neuronal output only (soma + AIS)
    out_feat = np.concatenate([counts, early_counts, late_counts, v_soma_max, vais_trace.max(axis=0)])

    return {
        "y": int(ex.label),
        "in_total_spikes": ex.spikes.sum(axis=0).tolist(),
        "in_first_spike_ms": [
            float(np.argmax(ex.spikes[:, c] > 0.5) * DT_MS) if np.any(ex.spikes[:, c] > 0.5) else -1.0
            for c in range(NUM_CHANNELS)
        ],
        "pre_spk_counts": pre_spk_counts.tolist(),
        "g_ampa_max": float(g_ampa_trace.max()),
        "g_nmda_max": float(g_nmda_trace.max()),
        "stp_u_mean": float(stp_u_trace.mean()),
        "stp_x_min": float(stp_x_trace.min()) if stp_x_trace.size else 1.0,
        "vd_peak_mV": float(v_dend_max.max()),
        "vd_peak_mean_mV": float(v_dend_max.mean()),
        "vd_t_peak_mean_ms": float(t_peak_ms.mean()),
        "vd_dur_m55_mean_ms": float(dur_m55_ms.mean()),
        "vd_dur_thresh_mean_ms": float(dur_thresh_ms.mean()),
        "dcaap_i_peak_pA": float(dcaap_i_trace.max()),
        "dcaap_frac_above_th": float(above_th.mean()),
        "dcaap_frac_asc": float(in_asc.mean()),
        "dcaap_frac_desc": float(in_desc.mean()),
        "vs_max_mV": float(v_soma_max.max()),
        "vais_max_mV": float(vais_trace.max()),
        "ais_spikes_total": float(counts.sum()),
        "ais_spikes_early": float(early_counts.sum()),
        "ais_spikes_late": float(late_counts.sum()),
        # Feature arrays for layer-by-layer linear probes
        "feat_in_2win": in_2win,
        "feat_in_8bin": in_8bin,
        "feat_vd_2win": np.concatenate([vd_early.reshape(-1), vd_late.reshape(-1)]),
        "feat_vd_tpeak": t_peak_ms.reshape(-1),
        "feat_vd_8bin": vd_8bin,
        "feat_neuronal_out": out_feat,
        "feat_readout_raw": raw_feat,
    }


def _summarize_stage(traces_tr: List[Dict[str, Any]], traces_te: List[Dict[str, Any]]) -> Dict[str, Any]:
    y_tr = np.array([t["y"] for t in traces_tr], dtype=int)
    y_te = np.array([t["y"] for t in traces_te], dtype=int)
    probes = {}
    for key in ["feat_in_2win", "feat_in_8bin", "feat_vd_2win", "feat_vd_tpeak", "feat_vd_8bin", "feat_neuronal_out", "feat_readout_raw"]:
        X_tr = np.stack([t[key] for t in traces_tr], axis=0)
        X_te = np.stack([t[key] for t in traces_te], axis=0)
        probes[key] = _linear_probe_acc(X_tr, y_tr, X_te, y_te)
    scalar_keys = [
        "g_ampa_max", "g_nmda_max", "stp_u_mean", "stp_x_min",
        "vd_peak_mV", "vd_peak_mean_mV", "vd_t_peak_mean_ms",
        "vd_dur_m55_mean_ms", "vd_dur_thresh_mean_ms",
        "dcaap_i_peak_pA", "dcaap_frac_above_th", "dcaap_frac_asc", "dcaap_frac_desc",
        "vs_max_mV", "vais_max_mV", "ais_spikes_total", "ais_spikes_early", "ais_spikes_late",
    ]
    means = {k: float(np.mean([t[k] for t in traces_te])) for k in scalar_keys}
    return {"probes": probes, "means": means}


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_phase5c_configs("cpu_float64")
    target_models = ["A_U4_Ref", "B_U6_Ref", "G_U6_DCaAP_STCConsolidated", "H_U6_DCaAP_CtxGated_STCConsolidated"]
    # Also add a pure control: U6_DCaAP WITH fixed_one_per_dendrite routing (separates dCaAP from learned routing!)
    import dataclasses
    cfgs["CTRL_U6_DCaAP_FixedRoute"] = dataclasses.replace(
        cfgs["B_U6_Ref"],
        name="CTRL_U6_DCaAP_FixedRoute",
        routing_mode="fixed_one_per_dendrite",
    )
    cfgs["CTRL_U4_Linear_LearnedRoute"] = dataclasses.replace(
        cfgs["A_U4_Ref"],
        name="CTRL_U4_Linear_LearnedRoute",
        routing_mode="learned",
        routing_grad_mode="combined",
    )
    all_models = target_models + ["CTRL_U6_DCaAP_FixedRoute", "CTRL_U4_Linear_LearnedRoute"]

    results: Dict[str, Any] = {"seeds": SEEDS, "pairs": {}}
    for pair_id in ["P3H_Dev_L1", "P3_TemporalSequence_OrderTransfer"]:
        results["pairs"][pair_id] = {}
        for mname in all_models:
            cfg = cfgs[mname]
            per_seed = []
            for s in SEEDS:
                sb = SeedBundle.from_sweep_seed(s)
                ds = generate_pair_dataset(pair_id, sb)  # type: ignore[arg-type]
                model = Phase5TransferNetwork(cfg, sb.model_init_seed)
                # 1) Untrained Task B trace
                tr_b_init = [_trace_trial(model, ex) for ex in ds["train_b"]]
                te_b_init = [_trace_trial(model, ex) for ex in ds["test_b"]]
                init_b = _summarize_stage(tr_b_init, te_b_init)

                # 2) Train Task A (full 60 trials), then trace Task A & Task B
                for ex in ds["train_a"]:
                    model.run_trial(ex, learn=True)
                acc_a_online = float(np.mean([model.run_trial(ex, learn=False)["correct"] for ex in ds["test_a"]]))
                model.consolidate_routing(); model.consolidate_weights()
                # Train Task B (full 60 trials)
                for ex in ds["train_b"]:
                    model.run_trial(ex, learn=True)
                acc_b_online = float(np.mean([model.run_trial(ex, learn=False)["correct"] for ex in ds["test_b"]]))

                tr_b_post = [_trace_trial(model, ex) for ex in ds["train_b"]]
                te_b_post = [_trace_trial(model, ex) for ex in ds["test_b"]]
                post_b = _summarize_stage(tr_b_post, te_b_post)

                route_p = model.routing_distribution().tolist()
                per_seed.append({
                    "seed": s,
                    "acc_a_online": acc_a_online,
                    "acc_b_online": acc_b_online,
                    "route_entropy": model.route_entropy(),
                    "route_p": route_p,
                    "init_b": init_b,
                    "post_b": post_b,
                })
            # Aggregate across seeds
            agg_probes_init = {k: float(np.mean([x["init_b"]["probes"][k] for x in per_seed])) for k in per_seed[0]["init_b"]["probes"]}
            agg_probes_post = {k: float(np.mean([x["post_b"]["probes"][k] for x in per_seed])) for k in per_seed[0]["post_b"]["probes"]}
            agg_means_post = {k: float(np.mean([x["post_b"]["means"][k] for x in per_seed])) for k in per_seed[0]["post_b"]["means"]}
            results["pairs"][pair_id][mname] = {
                "acc_a_online": float(np.mean([x["acc_a_online"] for x in per_seed])),
                "acc_b_online": float(np.mean([x["acc_b_online"] for x in per_seed])),
                "route_entropy": float(np.mean([x["route_entropy"] for x in per_seed])),
                "probes_init_b": agg_probes_init,
                "probes_post_b": agg_probes_post,
                "means_post_b": agg_means_post,
                "per_seed": per_seed,
            }
            print(
                f"[{pair_id:12s}] {mname:36s} | A={results['pairs'][pair_id][mname]['acc_a_online']:.3f} "
                f"B={results['pairs'][pair_id][mname]['acc_b_online']:.3f} | "
                f"Probes(post B): in2w={agg_probes_post['feat_in_2win']:.3f} "
                f"vd2w={agg_probes_post['feat_vd_2win']:.3f} vd8b={agg_probes_post['feat_vd_8bin']:.3f} "
                f"vdtp={agg_probes_post['feat_vd_tpeak']:.3f} out={agg_probes_post['feat_neuronal_out']:.3f} "
                f"ro={agg_probes_post['feat_readout_raw']:.3f} | "
                f"vdPk={agg_means_post['vd_peak_mV']:+.1f}mV dCaAP={agg_means_post['dcaap_i_peak_pA']:.0f}pA "
                f"asc={agg_means_post['dcaap_frac_asc']:.3f} desc={agg_means_post['dcaap_frac_desc']:.3f} "
                f"AISspk={agg_means_post['ais_spikes_total']:.2f}",
                flush=True,
            )

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DONE in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

