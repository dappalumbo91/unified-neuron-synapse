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


def test_phase5_batched_rejects_float32_online_learning() -> None:
    from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

    cfg = Phase5Config(name="bad_batched_f32", precision_mode="float32_inference_only")
    with pytest.raises(PrecisionPolicyError):
        BatchedPhase5TransferNetwork(cfg, model_init_seeds=[601, 602])


def test_phase5_batched_parity_cpu_and_eval_chunk() -> None:
    from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

    cfg = Phase5Config(
        name="batched_parity_cpu",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cpu_float64",
    )
    seeds = [SeedBundle.from_sweep_seed(s) for s in (601, 602)]
    dsets = [
        generate_pair_dataset("P1_NonlinearXOR_TemporalShift", s, n_train_a=2, n_test_a=3, n_train_b=2, n_test_b=3)
        for s in seeds
    ]
    ms = [s.model_init_seed for s in seeds]

    sc = [Phase5TransferNetwork(cfg, model_init_seed=m) for m in ms]
    bt = BatchedPhase5TransferNetwork(cfg, model_init_seeds=ms)

    for ti in range(2):
        exs = [dsets[b]["train_a"][ti] for b in range(2)]
        rb = bt.run_trial_batch(exs, learn=True, use_oracle_context=True)
        for b in range(2):
            rs = sc[b].run_trial(exs[b], learn=True, use_oracle_context=True)
            assert rs["pred"] == rb[b]["pred"]

    for ti in range(2):
        exs = [dsets[b]["train_b"][ti] for b in range(2)]
        rb = bt.run_trial_batch(exs, learn=True, use_oracle_context=True)
        for b in range(2):
            rs = sc[b].run_trial(exs[b], learn=True, use_oracle_context=True)
            assert rs["pred"] == rb[b]["pred"]

    # Check chunked evaluate_trials_batch under inferred context (non-oracle EMA)
    ev_bt = bt.evaluate_trials_batch([d["test_b"] for d in dsets], use_oracle_context=False, eval_chunk_size=3)
    for b in range(2):
        ev_sc = sc[b].evaluate_trials(dsets[b]["test_b"], use_oracle_context=False)
        assert ev_sc["acc"] == ev_bt[b]["acc"]
        assert ev_sc["context_id_acc"] == ev_bt[b]["context_id_acc"]

    w_sc = np.stack([[float(s.w.item()) for s in sc[b].core.net.synapses] for b in range(2)])
    w_bt = bt.w.detach().cpu().numpy()
    assert float(np.max(np.abs(w_sc - w_bt))) < 1e-12
    assert float(np.max(np.abs(np.stack([sc[b].ro_W for b in range(2)]) - bt.ro_W))) < 1e-12
    assert float(np.max(np.abs(np.stack([sc[b].routing_logits for b in range(2)]) - bt.routing_logits))) < 1e-12
    assert float(np.max(np.abs(np.stack([sc[b].context_state for b in range(2)]) - bt.context_state))) < 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available for batched cuda_float64 audit")
def test_phase5_batched_isolation_and_order_invariance() -> None:
    from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

    cfg = Phase5Config(
        name="batched_iso_cuda",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cuda_float64",
    )
    seeds = [SeedBundle.from_sweep_seed(s) for s in (601, 602, 603)]
    dsets = [
        generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", s, n_train_a=3, n_test_a=2, n_train_b=3, n_test_b=2)
        for s in seeds
    ]
    ms = [s.model_init_seed for s in seeds]

    net_a = BatchedPhase5TransferNetwork(cfg, model_init_seeds=ms)
    net_b = BatchedPhase5TransferNetwork(cfg, model_init_seeds=ms)
    net_b.w[0] = torch.full_like(net_b.w[0], 1.95)
    net_b.routing_logits[0] = 2.0

    for ti in range(3):
        exs_a = [dsets[b]["train_a"][ti] for b in range(3)]
        exs_b = [dsets[2]["train_b"][ti], dsets[1]["train_a"][ti], dsets[2]["train_a"][ti]]
        net_a.run_trial_batch(exs_a, learn=True, use_oracle_context=True)
        net_b.run_trial_batch(exs_b, learn=True, use_oracle_context=True)

    # Exact 0.0 cross-member contamination
    assert float(torch.max(torch.abs(net_a.w[1:] - net_b.w[1:])).item()) == 0.0
    assert float(torch.max(torch.abs(net_a.v_out[1:] - net_b.v_out[1:])).item()) == 0.0
    assert float(np.max(np.abs(net_a.ro_W[1:] - net_b.ro_W[1:]))) == 0.0
    assert float(np.max(np.abs(net_a.routing_logits[1:] - net_b.routing_logits[1:]))) == 0.0
    assert float(np.max(np.abs(net_a.context_state[1:] - net_b.context_state[1:]))) == 0.0

    # Batch-order invariance
    net_rev = BatchedPhase5TransferNetwork(cfg, model_init_seeds=list(reversed(ms)))
    for ti in range(3):
        exs_rev = [dsets[b]["train_a"][ti] for b in reversed(range(3))]
        net_rev.run_trial_batch(exs_rev, learn=True, use_oracle_context=True)
    assert float(torch.max(torch.abs(net_a.w - torch.flip(net_rev.w, dims=[0]))).item()) == 0.0
    assert float(np.max(np.abs(net_a.ro_W - net_rev.ro_W[::-1]))) == 0.0


def test_phase5_remediation_opt_in_defaults_preserve_original():
    """Default Phase5Config fields keep all remediation flags off (bit-identical to original U0..U6)."""
    cfg = Phase5Config(name="U3_DefaultCheck", precision_mode="cpu_float64")
    assert cfg.readout_center is False
    assert cfg.readout_scale is False
    assert cfg.readout_bias_l2 == 0.0
    assert cfg.dendritic_mode == "linear"
    assert cfg.temporal_feature_mode == "peak_only"
    assert cfg.routing_init_std == 0.0
    assert cfg.routing_grad_mode == "default"
    net = Phase5TransferNetwork(cfg, model_init_seed=601)
    assert net.feat_dim == 16
    assert net.accounting().stored_trainable_params == 42
    assert net.accounting().functional_dof == 25
    assert net.accounting().extra_state_scalars == 32


def test_phase5_remediation_scalar_vs_batched_parity():
    """Scalar and batched paths agree on opt-in remediation flags (centering, scaling, 2W, dCaAP, routing)."""
    from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

    cfg = Phase5Config(
        name="U6_Remed_Parity",
        routing_mode="learned",
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        area_conserved=True,
        precision_mode="cpu_float64",
        lr_readout=0.02,
        readout_center=True,
        readout_scale=True,
        readout_bias_l2=0.01,
        dendritic_mode="gidon_dcaap",
        temporal_feature_mode="two_window_dend",
        routing_init_std=0.25,
        routing_grad_mode="combined",
    )
    sb = SeedBundle.from_sweep_seed(601)
    ds = generate_pair_dataset("P1_NonlinearXOR_TemporalShift", sb, n_train_a=4, n_test_a=4, n_train_b=4, n_test_b=4)

    s_net = Phase5TransferNetwork(cfg, sb.model_init_seed)
    b_net = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])

    assert s_net.feat_dim == 24
    assert np.allclose(s_net.routing_logits, b_net.routing_logits[0], atol=0.0)

    for ex in ds["train_a"]:
        rs = s_net.run_trial(ex, learn=True, freeze_shared=False, use_oracle_context=True)
        rb = b_net.run_trial_batch([ex], learn=True, freeze_shared=False, use_oracle_context=True)[0]
        assert rs["pred"] == rb["pred"]

    assert np.allclose(s_net.ro_W, b_net.ro_W[0], atol=1e-11)
    assert np.allclose(s_net.ro_b, b_net.ro_b[0], atol=1e-11)
    assert np.allclose(s_net.routing_logits, b_net.routing_logits[0], atol=1e-11)
    assert np.allclose(s_net.feat_ema_mean, b_net.feat_ema_mean[0], atol=1e-11)

    ev_s = s_net.evaluate_trials(ds["test_a"], use_oracle_context=True)
    ev_b = b_net.evaluate_trials_batch([ds["test_a"]], use_oracle_context=True)[0]
    assert ev_s["acc"] == ev_b["acc"]
