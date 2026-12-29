"""Read-only diagnostic for exact-0.500 H3 readout candidates on dev seeds (601..602).

Inspects spike counts, soma/dendrite peak voltages, synaptic weights, readout features,
readout weights, logits, prediction class balance, context state, and routing distribution.
Never touches confirmation seeds (701..710) and modifies no source code or protocol files.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)


def inspect_candidate(cfg: Phase5Config, pair_id: str, seed: int) -> Dict[str, Any]:
    assert 601 <= seed <= 605, f"Dev seeds only! Got {seed}"
    sb = SeedBundle.from_sweep_seed(seed)
    pair = generate_pair_dataset(pair_id, sb)
    net = Phase5TransferNetwork(cfg, sb.model_init_seed)

    def get_syn_w() -> List[float]:
        return [float(s.w.item()) for s in net.core.net.synapses]

    def eval_detailed(trials) -> Dict[str, Any]:
        preds = []
        labels = []
        logit_diffs = []
        counts_list = []
        early_list = []
        late_list = []
        vs_list = []
        vd_list = []
        feat_list = []
        for ex in trials:
            net.core.reset_trial_state()
            T = ex.spikes.shape[0]
            mid = T // 2
            c_net = net.core.net
            out_ids = list(net.core.column_neuron_ids[(0, 0)][: net.num_out])
            in_ids = list(net.core.input_neuron_ids)
            import torch
            pulse_t = torch.tensor([[net.core.config.input_current_pA]], dtype=net.dtype, device=net.device)
            early = np.zeros(net.num_out)
            late = np.zeros(net.num_out)
            vs = np.full(net.num_out, -1e9)
            vd = np.full((net.num_out, net.K), -1e9)
            soma_idxs = [c_net.neurons[nid].soma_idx for nid in out_ids]
            for t_idx in range(T):
                i_ext = {}
                row = ex.spikes[t_idx]
                for ch in range(4):
                    if row[ch] > 0.5:
                        i_ext[in_ids[net.channel_perm[ch]]] = pulse_t
                outs = c_net.step(i_ext_by_neuron=i_ext, modulator_delta=0.0, dt_ms=0.5)
                for ui, nid in enumerate(out_ids):
                    o = outs[nid]
                    spk = float(o.spikes[0].item())
                    if t_idx < mid:
                        early[ui] += spk
                    else:
                        late[ui] += spk
                    vs[ui] = max(vs[ui], float(o.v_mV[0, soma_idxs[ui]].item()))
                    vd[ui] = np.maximum(vd[ui], o.v_mV[0, : net.K].detach().cpu().numpy())
            cnt = early + late
            feat = net._build_readout_features(cnt, early, late, vs, vd)
            c_vec, _ = net.infer_context_state(ex.spikes, oracle_context=ex.context_id)
            if cfg.readout_mode == "H3_branch_specific":
                logits = np.zeros(2, dtype=np.float64)
                for m in range(net.num_contexts):
                    logits += c_vec[m] * (net.ro_W[m] @ feat + net.ro_b[m])
            else:
                logits = net.ro_W @ feat + net.ro_b
            pred = int(np.argmax(logits))
            preds.append(pred)
            labels.append(int(ex.label))
            logit_diffs.append(float(logits[0] - logits[1]))
            counts_list.append(cnt)
            early_list.append(early)
            late_list.append(late)
            vs_list.append(vs)
            vd_list.append(vd)
            feat_list.append(feat)

        preds_a = np.asarray(preds)
        labels_a = np.asarray(labels)
        counts_a = np.asarray(counts_list)
        vs_a = np.asarray(vs_list)
        vd_a = np.asarray(vd_list)
        feat_a = np.asarray(feat_list)
        ld_a = np.asarray(logit_diffs)
        m0 = labels_a == 0
        m1 = labels_a == 1
        return {
            "acc": float(np.mean(preds_a == labels_a)),
            "n_pred_0": int(np.sum(preds_a == 0)),
            "n_pred_1": int(np.sum(preds_a == 1)),
            "logit_diff_min": float(np.min(ld_a)),
            "logit_diff_max": float(np.max(ld_a)),
            "logit_diff_mean_c0": float(np.mean(ld_a[m0])),
            "logit_diff_mean_c1": float(np.mean(ld_a[m1])),
            "mean_spikes_out0_out1": counts_a.mean(axis=0).tolist(),
            "frac_silent_trials": float(np.mean(counts_a.sum(axis=1) == 0)),
            "mean_vsoma_max": vs_a.mean(axis=0).tolist(),
            "mean_vdend_max_c0": vd_a[m0].mean(axis=0).tolist(),
            "mean_vdend_max_c1": vd_a[m1].mean(axis=0).tolist(),
            "feat_mean_l2_diff_c0_c1": float(np.linalg.norm(feat_a[m0].mean(axis=0) - feat_a[m1].mean(axis=0))),
            "feat_std_mean": float(feat_a.std(axis=0).mean()),
        }

    w_init = get_syn_w()
    ro_W_init = net.ro_W.copy()
    ro_b_init = net.ro_b.copy()

    # Train Task A (60 trials)
    for ex in pair["train_a"]:
        net.run_trial(ex, learn=True, freeze_shared=False, use_oracle_context=True)
    w_after_a = get_syn_w()
    ro_W_after_a = net.ro_W.copy()
    ro_b_after_a = net.ro_b.copy()
    eval_a_before = eval_detailed(pair["test_a"])

    # Train Task B (60 trials)
    for ex in pair["train_b"]:
        net.run_trial(ex, learn=True, freeze_shared=False, use_oracle_context=True)
    w_after_b = get_syn_w()
    ro_W_after_b = net.ro_W.copy()
    ro_b_after_b = net.ro_b.copy()
    eval_b_after = eval_detailed(pair["test_b"])

    return {
        "pair": pair_id,
        "candidate": cfg.name,
        "seed": seed,
        "syn_w_init_min_max": [min(w_init), max(w_init)],
        "syn_w_after_a": [round(x, 4) for x in w_after_a],
        "syn_w_after_b": [round(x, 4) for x in w_after_b],
        "ro_W_norm_init_a_b": [
            float(np.linalg.norm(ro_W_init)),
            float(np.linalg.norm(ro_W_after_a)),
            float(np.linalg.norm(ro_W_after_b)),
        ],
        "ro_W_maxabs_a_b": [
            float(np.max(np.abs(ro_W_after_a))),
            float(np.max(np.abs(ro_W_after_b))),
        ],
        "ro_b_after_a": np.round(ro_b_after_a, 4).tolist(),
        "ro_b_after_b": np.round(ro_b_after_b, 4).tolist(),
        "route_entropy": net.route_entropy(),
        "eval_a_before": eval_a_before,
        "eval_b_after": eval_b_after,
    }


def main() -> None:
    cases = [
        (Phase5Config(name="U2_FixedK4_H3_Shared", routing_mode="fixed_one_per_dendrite", readout_mode="H3_shared_linear", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P1_NonlinearXOR_TemporalShift", 601),
        (Phase5Config(name="U2_FixedK4_H3_Shared", routing_mode="fixed_one_per_dendrite", readout_mode="H3_shared_linear", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P2_Cap7_PartialConflict_Reuse", 601),
        (Phase5Config(name="U2_FixedK4_H3_Shared", routing_mode="fixed_one_per_dendrite", readout_mode="H3_shared_linear", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P3_TemporalSequence_OrderTransfer", 601),
        (Phase5Config(name="U3_FixedK4_H3_BranchConcat", routing_mode="fixed_one_per_dendrite", readout_mode="H3_branch_concat", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P1_NonlinearXOR_TemporalShift", 601),
        (Phase5Config(name="U3_FixedK4_H3_BranchConcat", routing_mode="fixed_one_per_dendrite", readout_mode="H3_branch_concat", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P3_TemporalSequence_OrderTransfer", 601),
        (Phase5Config(name="U4_FixedK4_H3_BranchSpecific", routing_mode="fixed_one_per_dendrite", readout_mode="H3_branch_specific", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P1_NonlinearXOR_TemporalShift", 601),
        (Phase5Config(name="U4_FixedK4_H3_BranchSpecific", routing_mode="fixed_one_per_dendrite", readout_mode="H3_branch_specific", num_dendrites=4, area_conserved=True, precision_mode="cpu_float64"), "P3_TemporalSequence_OrderTransfer", 601),
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(inspect_candidate, [c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases]))
    for (cfg, pair_id, seed), r in zip(cases, results):
        eb = r["eval_b_after"]
        ea = r["eval_a_before"]
        print(
            f"{cfg.name:<30} {pair_id[:2]} s{seed} | "
            f"A: acc={ea['acc']:.3f} pred0/1={ea['n_pred_0']}/{ea['n_pred_1']} silent={ea['frac_silent_trials']:.2f} "
            f"spk={[round(x,2) for x in ea['mean_spikes_out0_out1']]} | "
            f"B: acc={eb['acc']:.3f} pred0/1={eb['n_pred_0']}/{eb['n_pred_1']} silent={eb['frac_silent_trials']:.2f} "
            f"spk={[round(x,2) for x in eb['mean_spikes_out0_out1']]} "
            f"dL=[{eb['logit_diff_min']:+.3f},{eb['logit_diff_max']:+.3f}] "
            f"|W|={r['ro_W_norm_init_a_b'][2]:.3f} featDiff={eb['feat_mean_l2_diff_c0_c1']:.4f}",
            flush=True,
        )
    out = Path("docs/validation/V0_8_0_PHASE5_DEV_DIAGNOSTIC.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved diagnostic to {out}")


if __name__ == "__main__":
    main()
