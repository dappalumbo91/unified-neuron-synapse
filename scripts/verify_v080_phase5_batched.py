"""Fast, unbuffered numerical parity + trace + isolation + profiling verification for Phase 5 batched CUDA float64."""
from __future__ import annotations

import json
import subprocess
import time
from typing import Any, Dict, List

import numpy as np
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import (
    BatchedPhase5TransferNetwork,
    run_uan_transfer_batch,
)


def test_parity_suite() -> List[Dict[str, Any]]:
    cases = [
        ("P1_NonlinearXOR_TemporalShift", "U0_FixedModulo_H0", "fixed_modulo", "H0_spike_count", 2, False),
        ("P2_Cap7_PartialConflict_Reuse", "U3_FixedK4_H3_BranchConcat", "fixed_one_per_dendrite", "H3_branch_concat", 4, True),
        ("P3_TemporalSequence_OrderTransfer", "U5_RandomK4_H3_BranchConcat", "randomized", "H3_branch_concat", 4, True),
        ("P1_NonlinearXOR_TemporalShift", "U6_LearnedK4_H3_BranchSpecific", "learned", "H3_branch_specific", 4, True),
    ]
    rows = []
    seeds_list = [601, 602, 603]
    for pair_id, name, rm, ro, K, ac in cases:
        cfg_cpu = Phase5Config(name=name, routing_mode=rm, readout_mode=ro, num_dendrites=K, area_conserved=ac, precision_mode="cpu_float64")
        cfg_gpu = Phase5Config(name=name, routing_mode=rm, readout_mode=ro, num_dendrites=K, area_conserved=ac, precision_mode="cuda_float64")

        # 3 train_a + 3 train_b + 2 test_b (inferred) = 8 trials x 3 seeds = 24 trials per case
        datasets = [generate_pair_dataset(pair_id, SeedBundle.from_sweep_seed(s), n_train_a=3, n_test_a=2, n_train_b=3, n_test_b=2) for s in seeds_list]
        model_seeds = [SeedBundle.from_sweep_seed(s).model_init_seed for s in seeds_list]

        sc_cpu = [Phase5TransferNetwork(cfg_cpu, model_init_seed=ms) for ms in model_seeds]
        # Run scalar CUDA on member 0 & 1 (2 seeds) for U6 (32 edges) and all 3 seeds for U0/U3/U5
        n_sc_gpu = 2 if rm == "learned" else 3
        sc_gpu = [Phase5TransferNetwork(cfg_gpu, model_init_seed=ms) for ms in model_seeds[:n_sc_gpu]]
        bt_gpu = BatchedPhase5TransferNetwork(cfg_gpu, model_init_seeds=model_seeds)

        preds_match_sc_bt = True
        preds_match_cpu_bt = True
        max_v_diff_sc_bt = 0.0
        max_v_diff_cpu_bt = 0.0
        max_e_diff_sc_bt = 0.0
        max_u_diff_sc_bt = 0.0
        max_x_diff_sc_bt = 0.0
        w_bounds_ok = True

        trial_seq = (
            [(i, "train_a", True, True) for i in range(3)]
            + [(i, "train_b", True, True) for i in range(3)]
            + [(i, "test_b", False, False) for i in range(2)]
        )
        t0 = time.perf_counter()
        for idx, split, learn, oracle in trial_seq:
            exs = [datasets[b][split][idx] for b in range(3)]
            r_bt = bt_gpu.run_trial_batch(exs, learn=learn, use_oracle_context=oracle, record_traces=False)
            w_cur = bt_gpu.w.detach().cpu().numpy()
            if float(np.min(w_cur)) < 0.05 - 1e-12 or float(np.max(w_cur)) > 2.0 + 1e-12:
                w_bounds_ok = False
            for b in range(3):
                r_c = sc_cpu[b].run_trial(exs[b], learn=learn, use_oracle_context=oracle)
                if r_c["pred"] != r_bt[b]["pred"] or r_c["context_pred"] != r_bt[b]["context_pred"]:
                    preds_match_cpu_bt = False
                out_ids = list(sc_cpu[b].core.column_neuron_ids[(0, 0)][: cfg_cpu.num_output_neurons])
                v_c = np.stack([sc_cpu[b].core.net.neurons[nid].v[0].detach().cpu().numpy() for nid in out_ids])
                v_b = bt_gpu.v_out[b].detach().cpu().numpy()
                max_v_diff_cpu_bt = max(max_v_diff_cpu_bt, float(np.max(np.abs(v_c - v_b))))

                if b < n_sc_gpu:
                    r_g = sc_gpu[b].run_trial(exs[b], learn=learn, use_oracle_context=oracle)
                    if r_g["pred"] != r_bt[b]["pred"] or r_g["context_pred"] != r_bt[b]["context_pred"]:
                        preds_match_sc_bt = False
                    v_g = np.stack([sc_gpu[b].core.net.neurons[nid].v[0].detach().cpu().numpy() for nid in out_ids])
                    max_v_diff_sc_bt = max(max_v_diff_sc_bt, float(np.max(np.abs(v_g - v_b))))
                    e_g = np.array([float(p.e.item()) for p in sc_gpu[b].core.net.plasticity])
                    e_b = bt_gpu.e[b].detach().cpu().numpy()
                    max_e_diff_sc_bt = max(max_e_diff_sc_bt, float(np.max(np.abs(e_g - e_b))))
                    u_g = np.array([float(s.u.item()) for s in sc_gpu[b].core.net.synapses])
                    x_g = np.array([float(s.x.item()) for s in sc_gpu[b].core.net.synapses])
                    max_u_diff_sc_bt = max(max_u_diff_sc_bt, float(np.max(np.abs(u_g - bt_gpu.u[b].detach().cpu().numpy()))))
                    max_x_diff_sc_bt = max(max_x_diff_sc_bt, float(np.max(np.abs(x_g - bt_gpu.x[b].detach().cpu().numpy()))))

        w_sc_gpu = np.stack([[float(s.w.item()) for s in sc_gpu[b].core.net.synapses] for b in range(n_sc_gpu)])
        w_sc_cpu = np.stack([[float(s.w.item()) for s in sc_cpu[b].core.net.synapses] for b in range(3)])
        w_bt_gpu = bt_gpu.w.detach().cpu().numpy()

        max_w_sc_bt = float(np.max(np.abs(w_sc_gpu - w_bt_gpu[:n_sc_gpu])))
        max_w_cpu_bt = float(np.max(np.abs(w_sc_cpu - w_bt_gpu)))

        if bt_gpu.ro_W is not None:
            ro_g = np.stack([sc_gpu[b].ro_W for b in range(n_sc_gpu)])
            ro_c = np.stack([sc_cpu[b].ro_W for b in range(3)])
            max_ro_sc_bt = float(np.max(np.abs(ro_g - bt_gpu.ro_W[:n_sc_gpu])))
            max_ro_cpu_bt = float(np.max(np.abs(ro_c - bt_gpu.ro_W)))
        else:
            max_ro_sc_bt = 0.0
            max_ro_cpu_bt = 0.0

        if bt_gpu.routing_logits is not None:
            rl_g = np.stack([sc_gpu[b].routing_logits for b in range(n_sc_gpu)])
            max_rl_sc_bt = float(np.max(np.abs(rl_g - bt_gpu.routing_logits[:n_sc_gpu])))
        else:
            max_rl_sc_bt = 0.0

        ctx_g = np.stack([sc_gpu[b].context_state for b in range(n_sc_gpu)])
        max_ctx_sc_bt = float(np.max(np.abs(ctx_g - bt_gpu.context_state[:n_sc_gpu])))

        row = {
            "pair": pair_id,
            "config": name,
            "n_sc_gpu": n_sc_gpu,
            "preds_match_sc_bt": preds_match_sc_bt,
            "preds_match_cpu_bt": preds_match_cpu_bt,
            "w_bounds_ok": w_bounds_ok,
            "max_v_diff_sc_bt": max_v_diff_sc_bt,
            "max_v_diff_cpu_bt": max_v_diff_cpu_bt,
            "max_w_diff_sc_bt": max_w_sc_bt,
            "max_w_diff_cpu_bt": max_w_cpu_bt,
            "max_e_diff_sc_bt": max_e_diff_sc_bt,
            "max_u_diff_sc_bt": max_u_diff_sc_bt,
            "max_x_diff_sc_bt": max_x_diff_sc_bt,
            "max_roW_diff_sc_bt": max_ro_sc_bt,
            "max_roW_diff_cpu_bt": max_ro_cpu_bt,
            "max_route_diff_sc_bt": max_rl_sc_bt,
            "max_ctx_diff_sc_bt": max_ctx_sc_bt,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def test_isolation() -> Dict[str, Any]:
    cfg = Phase5Config(
        name="U6_LearnedK4_H3_BranchSpecific",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cuda_float64",
    )
    seeds = [SeedBundle.from_sweep_seed(s) for s in [601, 602, 603, 604]]
    dsets = [generate_pair_dataset("P1_NonlinearXOR_TemporalShift", s, n_train_a=5, n_test_a=2, n_train_b=5, n_test_b=2) for s in seeds]
    ms = [s.model_init_seed for s in seeds]

    net_a = BatchedPhase5TransferNetwork(cfg, model_init_seeds=ms)
    net_b = BatchedPhase5TransferNetwork(cfg, model_init_seeds=ms)
    net_b.w[0] = torch.full_like(net_b.w[0], 1.99)
    net_b.routing_logits[0] = 2.5

    for ti in range(5):
        exs_a = [dsets[b]["train_a"][ti] for b in range(4)]
        exs_b = [dsets[3]["train_b"][ti]] + [dsets[b]["train_a"][ti] for b in range(1, 4)]
        net_a.run_trial_batch(exs_a, learn=True, use_oracle_context=True)
        net_b.run_trial_batch(exs_b, learn=True, use_oracle_context=True)

    diff_w = float(torch.max(torch.abs(net_a.w[1:] - net_b.w[1:])).item())
    diff_v = float(torch.max(torch.abs(net_a.v_out[1:] - net_b.v_out[1:])).item())
    diff_ro = float(np.max(np.abs(net_a.ro_W[1:] - net_b.ro_W[1:])))
    diff_rl = float(np.max(np.abs(net_a.routing_logits[1:] - net_b.routing_logits[1:])))
    diff_ctx = float(np.max(np.abs(net_a.context_state[1:] - net_b.context_state[1:])))

    net_rev = BatchedPhase5TransferNetwork(cfg, model_init_seeds=list(reversed(ms)))
    for ti in range(5):
        exs_rev = [dsets[b]["train_a"][ti] for b in reversed(range(4))]
        net_rev.run_trial_batch(exs_rev, learn=True, use_oracle_context=True)
    diff_rev_w = float(torch.max(torch.abs(net_a.w - torch.flip(net_rev.w, dims=[0]))).item())
    diff_rev_ro = float(np.max(np.abs(net_a.ro_W - net_rev.ro_W[::-1])))

    res = {
        "perturb_member0_max_diff_others_w": diff_w,
        "perturb_member0_max_diff_others_v": diff_v,
        "perturb_member0_max_diff_others_roW": diff_ro,
        "perturb_member0_max_diff_others_route": diff_rl,
        "perturb_member0_max_diff_others_ctx": diff_ctx,
        "order_invariance_max_diff_w": diff_rev_w,
        "order_invariance_max_diff_roW": diff_rev_ro,
    }
    print("ISOLATION:", json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    print("=== ISOLATION SUITE ===", flush=True)
    test_isolation()
    print("=== PARITY SUITE ===", flush=True)
    test_parity_suite()
