"""Profile scalar vs batched CUDA float64 throughput, memory, and GPU/CPU utilization for Phase 5."""
from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork


def query_nvidia_smi() -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_mem_used_mib": int(parts[0]),
        "gpu_mem_total_mib": int(parts[1]),
        "gpu_util_pct": int(parts[2]),
        "gpu_mem_util_pct": int(parts[3]),
    }


def main():
    cfg = Phase5Config(
        name="U3_FixedK4_H3_BranchConcat",
        routing_mode="fixed_one_per_dendrite",
        readout_mode="H3_branch_concat",
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cuda_float64",
    )
    # Workload: 5 trials per experiment (T=160 steps, 6 neurons = 960 neuron-steps/trial = 4800 neuron-steps/exp)
    N_TRIALS = 5
    T_STEPS = 160
    N_NEURONS = 6
    base_ds = [
        generate_pair_dataset("P1_NonlinearXOR_TemporalShift", SeedBundle.from_sweep_seed(601 + (i % 5)), n_train_a=N_TRIALS, n_test_a=2, n_train_b=2, n_test_b=2)
        for i in range(5)
    ]

    smi_idle = query_nvidia_smi()
    print("IDLE_SMI:", json.dumps(smi_idle), flush=True)

    # 1) Scalar CUDA float64 reference (B=1, identical 5-trial workload)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sc_net = Phase5TransferNetwork(cfg, model_init_seed=SeedBundle.from_sweep_seed(601).model_init_seed)
    # Warmup 1 trial
    sc_net.run_trial(base_ds[0]["train_a"][0], learn=True, use_oracle_context=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ti in range(N_TRIALS):
        sc_net.run_trial(base_ds[0]["train_a"][ti], learn=True, use_oracle_context=True)
    torch.cuda.synchronize()
    sc_wall = time.perf_counter() - t0
    sc_smi = query_nvidia_smi()
    sc_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    sc_row = {
        "mode": "scalar_cuda_float64",
        "batch_size": 1,
        "trials_per_exp": N_TRIALS,
        "wall_s": round(sc_wall, 4),
        "wall_per_exp_s": round(sc_wall, 4),
        "est_full_1310_trial_exp_s": round(sc_wall * (1310.0 / N_TRIALS), 2),
        "exps_per_s": round(1.0 / sc_wall, 4),
        "neuron_steps_per_s": round((N_TRIALS * T_STEPS * N_NEURONS) / sc_wall, 1),
        "torch_peak_mem_mb": round(sc_peak_mb, 3),
        "speedup_vs_scalar": 1.0,
        **sc_smi,
    }
    print("PROFILE:", json.dumps(sc_row), flush=True)

    # 2) Batched CUDA float64 across batch sizes
    for B in [1, 5, 10, 15, 21, 35, 60, 105]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m_seeds = [SeedBundle.from_sweep_seed(601 + (i % 5)).model_init_seed + i for i in range(B)]
        bt_net = BatchedPhase5TransferNetwork(cfg, model_init_seeds=m_seeds)
        # Warmup 1 trial
        bt_net.run_trial_batch([base_ds[i % 5]["train_a"][0] for i in range(B)], learn=True, use_oracle_context=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ti in range(N_TRIALS):
            exs = [base_ds[i % 5]["train_a"][ti] for i in range(B)]
            bt_net.run_trial_batch(exs, learn=True, use_oracle_context=True)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        smi = query_nvidia_smi()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        wall_per_exp = wall / B
        row = {
            "mode": "batched_cuda_float64",
            "batch_size": B,
            "trials_per_exp": N_TRIALS,
            "wall_s": round(wall, 4),
            "wall_per_exp_s": round(wall_per_exp, 4),
            "est_full_1310_trial_exp_s": round(wall_per_exp * (1310.0 / N_TRIALS), 2),
            "exps_per_s": round(B / wall, 4),
            "neuron_steps_per_s": round((B * N_TRIALS * T_STEPS * N_NEURONS) / wall, 1),
            "torch_peak_mem_mb": round(peak_mb, 3),
            "speedup_vs_scalar": round(sc_wall / wall_per_exp, 2),
            **smi,
        }
        print("PROFILE:", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
