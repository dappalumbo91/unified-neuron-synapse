"""Phase 5C.9 unit tests: train/test leakage guard, determinism, seed governance, feature-group integrity, and ledger schema."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_ampa_normalization_revalidation import build_configs
from scripts.run_v080_phase5c9_wp1_trace_and_ais import (
    CONDITION_ORDER,
    SEEDS_PRIMARY,
    SEEDS_REPLICATION,
    STAGE_NAMES,
    extract_stage_features,
    fit_eval_decoders,
    generate_shift_probes,
)
from scripts.run_v080_phase5c9_wp2_coding_capacity import CODE_FAMILIES, extract_code_arrays
from scripts.run_v080_phase5c9_wp3_readout_attribution import (
    AGG_GROUPS,
    FEATURE_GROUPS,
    kfold_cv_linear,
    predict_linear_probe,
    safe_cos,
)
from scripts.run_v080_phase5c9_wp4_report_and_manifest import LEDGER_PATH, REQUIRED_LEDGER_KEYS
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork


def test_phase5c9_seed_governance_strictly_fresh():
    forbidden = set()
    for lo, hi in [
        (401, 405),
        (501, 510),
        (701, 710),
        (801, 805),
        (811, 815),
        (821, 825),
        (831, 835),
        (901, 910),  # strictly locked confirmation seeds
        (2841, 2845),
        (2851, 2860),
        (2861, 2870),
        (4101, 4115),
    ]:
        forbidden.update(range(lo, hi + 1))

    prim = set(SEEDS_PRIMARY)
    repl = set(SEEDS_REPLICATION)
    assert len(prim) == len(SEEDS_PRIMARY) == 10
    assert len(repl) == len(SEEDS_REPLICATION) == 10
    assert prim.isdisjoint(repl)
    assert prim.isdisjoint(forbidden)
    assert repl.isdisjoint(forbidden)


def test_phase5c9_decoder_zero_test_leakage():
    rng = np.random.default_rng(12345)
    X_tr = rng.normal(size=(60, 24))
    y_tr = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    X_te = rng.normal(size=(40, 24))
    y_te = np.array([0] * 20 + [1] * 20, dtype=np.int64)

    dec_a = fit_eval_decoders(X_tr, y_tr, X_te, y_te, lam=1.0)
    y_te_flipped = 1 - y_te
    X_te_perturbed = np.vstack([X_te, np.full((10, 24), 1e6)])
    y_te_perturbed = np.concatenate([y_te, np.zeros(10, dtype=np.int64)])

    dec_b = fit_eval_decoders(X_tr, y_tr, X_te, y_te_flipped, lam=1.0)
    dec_c = fit_eval_decoders(X_tr, y_tr, X_te_perturbed, y_te_perturbed, lam=1.0)

    assert np.array_equal(dec_a["w_lin"], dec_b["w_lin"])
    assert np.array_equal(dec_a["w_lin"], dec_c["w_lin"])
    assert dec_a["b_lin"] == dec_b["b_lin"] == dec_c["b_lin"]
    assert np.array_equal(dec_a["mu"], dec_c["mu"])
    assert np.array_equal(dec_a["sd"], dec_c["sd"])
    assert abs((dec_a["linear_test_acc"] + dec_b["linear_test_acc"]) - 1.0) < 1e-12

    preds_a, scores_a = predict_linear_probe(dec_a, X_te)
    preds_c, scores_c = predict_linear_probe(dec_c, X_te)
    assert np.array_equal(preds_a, preds_c)
    assert np.array_equal(scores_a, scores_c)


def test_phase5c9_determinism_and_stage_shapes():
    torch.set_num_threads(1)
    cfgs = build_configs()
    pair_id, cfg = cfgs["P3H_adex_nmdaOff_learned"]
    sb = SeedBundle.from_sweep_seed(2871)
    ds = generate_pair_dataset(pair_id, sb)

    net1 = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    net2 = BatchedPhase5TransferNetwork(cfg, [sb.model_init_seed])
    ex = ds["train_b"][0]
    out1 = net1.run_trial_batch([ex], learn=False, record_traces=True, record_full_diagnostics=True)[0]
    out2 = net2.run_trial_batch([ex], learn=False, record_traces=True, record_full_diagnostics=True)[0]

    sf1 = extract_stage_features(ex, out1)
    sf2 = extract_stage_features(ex, out2)
    assert set(STAGE_NAMES).issubset(set(sf1.keys()))
    for k in STAGE_NAMES + ["stage7_timing_only"]:
        assert np.array_equal(sf1[k], sf2[k])
    assert sf1["stage6_output_spike_count"].shape == (2,)
    assert sf1["stage7_timing_only"].shape == (9,)
    assert sf1["stage7_output_spike_timing"].shape == (13,)
    assert sf1["stage8a_readout_features"].shape == (24,)
    assert sf1["stage8b_readout_logits"].shape == (2,)

    p1 = generate_shift_probes(pair_id, sb, n_examples=10)
    p2 = generate_shift_probes(pair_id, sb, n_examples=10)
    assert list(p1.keys()) == list(p2.keys())
    for k in p1:
        assert np.array_equal(p1[k][0].spikes, p2[k][0].spikes)
        assert p1[k][0].label == p2[k][0].label

    rng = np.random.default_rng(77)
    X = rng.normal(size=(60, 12))
    y = (X[:, 0] > 0).astype(np.int64)
    assert kfold_cv_linear(X, y, k=5, lam=1.0) == kfold_cv_linear(X, y, k=5, lam=1.0)


def test_phase5c9_wp2_code_families_and_feature_partition():
    rng = np.random.default_rng(99)
    fake = {
        "b_tr_stage6_output_spike_count": rng.normal(size=(2, 10, 2)),
        "b_te_stage6_output_spike_count": rng.normal(size=(2, 6, 2)),
        "b_tr_stage7_timing_only": rng.normal(size=(2, 10, 9)),
        "b_te_stage7_timing_only": rng.normal(size=(2, 6, 9)),
        "b_tr_stage7_output_spike_timing": rng.normal(size=(2, 10, 13)),
        "b_te_stage7_output_spike_timing": rng.normal(size=(2, 6, 13)),
        "b_tr_stage8a_readout_features": rng.normal(size=(2, 10, 24)),
        "b_te_stage8a_readout_features": rng.normal(size=(2, 6, 24)),
    }
    codes = extract_code_arrays(fake)
    assert list(codes.keys()) == CODE_FAMILIES
    assert codes["count_only"][0].shape == (2, 10, 2)
    assert codes["timing_only"][0].shape == (2, 10, 9)
    assert codes["count_plus_timing"][0].shape == (2, 10, 13)
    assert codes["population_readout_features"][0].shape == (2, 10, 24)
    assert codes["readout_spikes_subcode"][0].shape == (2, 10, 6)
    assert codes["readout_subthreshold_subcode"][0].shape == (2, 10, 18)
    assert codes["readout_dend_temporal_subcode"][0].shape == (2, 10, 16)

    all_idx: list[int] = []
    for idxs in FEATURE_GROUPS.values():
        all_idx.extend(idxs)
    assert sorted(all_idx) == list(range(24))
    assert len(all_idx) == 24
    assert sorted(AGG_GROUPS["count_only"] + AGG_GROUPS["soma_only"] + AGG_GROUPS["all_temporal"]) == list(range(24))

    w = rng.normal(size=(24,))
    l2_sum = sum(float(np.sum(w[idxs] ** 2)) / float(np.sum(w ** 2)) for idxs in FEATURE_GROUPS.values())
    assert abs(l2_sum - 1.0) < 1e-12
    assert abs(safe_cos(w, w) - 1.0) < 1e-12
    assert safe_cos(np.zeros(4), w[:4]) == 0.0


def test_phase5c9_baseline_unchanged_and_ledger_schema_matches_line65():
    cfg_def = Phase5Config(name="5c9_def_check")
    assert cfg_def.ais_mode == "adex"
    assert cfg_def.nmda_enabled is False
    assert cfg_def.synapse_profile == "default"
    cfgs = build_configs()
    for cname in CONDITION_ORDER:
        assert cname in cfgs
        assert cfgs[cname][1].nmda_enabled is False
        assert cfgs[cname][1].routing_mode == "learned"
        assert cfgs[cname][1].temporal_feature_mode == "two_window_dend"

    lines = [l for l in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 65
    keys65 = list(json.loads(lines[64]).keys())
    assert keys65 == REQUIRED_LEDGER_KEYS
    assert len(REQUIRED_LEDGER_KEYS) == 21
