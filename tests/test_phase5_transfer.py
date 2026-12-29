"""Unit tests for v0.8.0 Phase 5 (Track A) transfer module."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    _build_baseline_model,
    generate_pair_dataset,
    run_baseline_transfer_seed,
)
from unified_neuron_synapse.precision import PrecisionPolicyError


def test_phase5_seed_separation_and_determinism() -> None:
    s1 = SeedBundle.from_sweep_seed(601)
    s2 = SeedBundle.from_sweep_seed(601)
    ds1 = generate_pair_dataset("P1_NonlinearXOR_TemporalShift", s1, n_train_a=10, n_test_a=6, n_train_b=10, n_test_b=6)
    ds2 = generate_pair_dataset("P1_NonlinearXOR_TemporalShift", s2, n_train_a=10, n_test_a=6, n_train_b=10, n_test_b=6)
    assert np.array_equal(ds1["train_a"][0].spikes, ds2["train_a"][0].spikes)
    assert [e.label for e in ds1["train_a"]] == [e.label for e in ds2["train_a"]]

    # Changing only env_seed changes trial ordering, while separate seed fields remain distinct
    s_env = SeedBundle(sweep_seed=601, model_init_seed=601, data_gen_seed=s1.data_gen_seed, env_seed=s1.env_seed + 99)
    ds_env = generate_pair_dataset("P1_NonlinearXOR_TemporalShift", s_env, n_train_a=10, n_test_a=6, n_train_b=10, n_test_b=6)
    assert [e.label for e in ds1["train_a"]] != [e.label for e in ds_env["train_a"]]


def test_phase5_zero_test_leakage_and_reset_control() -> None:
    seeds = SeedBundle.from_sweep_seed(601)
    ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", seeds, n_train_a=6, n_test_a=4, n_train_b=4, n_test_b=4)
    cfg = Phase5Config(
        name="leak_test",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        precision_mode="cpu_float64",
    )
    net = Phase5TransferNetwork(cfg, model_init_seed=seeds.model_init_seed)
    init_w = [float(s.w.item()) for s in net.core.net.synapses]
    init_ro = net.ro_W.copy()
    init_rt = net.routing_logits.copy()

    # Train 4 trials
    for ex in ds["train_a"][:4]:
        net.run_trial(ex, learn=True, use_oracle_context=True)

    w_after_train = [float(s.w.item()) for s in net.core.net.synapses]
    ro_after_train = net.ro_W.copy()
    rt_after_train = net.routing_logits.copy()
    proto_after_train = net.context_prototypes.copy()
    counts_after_train = net.context_counts.copy()

    # Evaluate on test trials (learn=False): must NOT mutate weights, readout, routing, or context prototypes
    net.evaluate_trials(ds["test_a"], use_oracle_context=False)
    assert [float(s.w.item()) for s in net.core.net.synapses] == w_after_train
    assert np.array_equal(net.ro_W, ro_after_train)
    assert np.array_equal(net.routing_logits, rt_after_train)
    assert np.array_equal(net.context_prototypes, proto_after_train)
    assert np.array_equal(net.context_counts, counts_after_train)

    # Reset control must restore exact initial parameters and clear context prototypes
    net.reset_learned_representations()
    assert [float(s.w.item()) for s in net.core.net.synapses] == init_w
    assert np.array_equal(net.ro_W, init_ro)
    assert np.array_equal(net.routing_logits, init_rt)
    assert np.all(net.context_counts == 0.0)


def test_phase5_parameter_accounting_and_no_class_to_branch_handcoding() -> None:
    for rmode in ("fixed_modulo", "fixed_one_per_dendrite", "randomized", "learned"):
        for romode in ("H0_spike_count", "H1_branch_tiebreak", "H3_shared_linear", "H3_branch_concat", "H3_branch_specific"):
            cfg = Phase5Config(
                name=f"{rmode}_{romode}",
                routing_mode=rmode,
                readout_mode=romode,
                num_dendrites=2 if rmode == "fixed_modulo" else 4,
                precision_mode="cpu_float64",
            )
            net = Phase5TransferNetwork(cfg, model_init_seed=601)
            acc = net.accounting()
            assert acc.stored_trainable_params == (
                acc.synaptic_trainable_params + acc.readout_trainable_params + acc.routing_trainable_params
            )
            assert acc.functional_dof <= acc.stored_trainable_params
            if rmode == "learned":
                # Uniform initial routing distribution: no hand-encoded class-to-branch mapping
                p = net.routing_distribution()
                assert np.allclose(p, 1.0 / net.K)

    # Baseline stored params vs functional DoF check
    _, _, s8, d8 = _build_baseline_model("Baseline_Linear_Count_8p", 601)
    assert s8 == 8 and d8 == 4
    _, _, s16, d16 = _build_baseline_model("Baseline_Linear_TwoWindow_16p", 601)
    assert s16 == 16 and d16 == 8


def test_phase5_precision_policy_blocks_float32_online_learning() -> None:
    cfg = Phase5Config(name="bad_f32", precision_mode="float32_inference_only")
    with pytest.raises(PrecisionPolicyError):
        Phase5TransferNetwork(cfg, model_init_seed=601)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available for cuda_float64 audit")
def test_phase5_cpu_vs_cuda_float64_precision_audit() -> None:
    seeds = SeedBundle.from_sweep_seed(601)
    ds = generate_pair_dataset("P1_NonlinearXOR_TemporalShift", seeds, n_train_a=3, n_test_a=2, n_train_b=2, n_test_b=2)

    cfg_cpu = Phase5Config(
        name="audit_cpu",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        precision_mode="cpu_float64",
    )
    cfg_gpu = Phase5Config(
        name="audit_gpu",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        precision_mode="cuda_float64",
    )
    net_cpu = Phase5TransferNetwork(cfg_cpu, model_init_seed=601)
    net_gpu = Phase5TransferNetwork(cfg_gpu, model_init_seed=601)

    for ex in ds["train_a"]:
        r_c = net_cpu.run_trial(ex, learn=True, use_oracle_context=True)
        r_g = net_gpu.run_trial(ex, learn=True, use_oracle_context=True)
        assert r_c["pred"] == r_g["pred"]

    w_cpu = np.array([float(s.w.item()) for s in net_cpu.core.net.synapses])
    w_gpu = np.array([float(s.w.item()) for s in net_gpu.core.net.synapses])
    assert float(np.max(np.abs(w_cpu - w_gpu))) < 1e-12
    assert float(np.max(np.abs(net_cpu.ro_W - net_gpu.ro_W))) < 1e-12
    assert float(np.max(np.abs(net_cpu.routing_logits - net_gpu.routing_logits))) < 1e-12
    assert float(np.max(np.abs(net_cpu.context_state - net_gpu.context_state))) < 1e-12


def test_phase5_baseline_runner_smoke() -> None:
    seeds = SeedBundle.from_sweep_seed(601)
    res = run_baseline_transfer_seed("Baseline_Linear_Count_8p", "P1_NonlinearXOR_TemporalShift", seeds)
    assert res["accounting"]["stored_trainable_params"] == 8
    assert res["accounting"]["functional_dof"] == 4
    assert "60" in res["curve_ab"]
