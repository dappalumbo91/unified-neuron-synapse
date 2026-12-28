"""Append the six standardized v0.7.2 validation records to the append-only scientific ledger."""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from unified_neuron_synapse.validation.ledger import LedgerRecord, append_ledger_record, render_ledger_markdown, sha256_file  # noqa: E402

LEDGER = ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
LEDGER_MD = ROOT / "docs" / "validation" / "SCIENTIFIC_RESULTS_LEDGER.md"
FIRST_40_SHA256 = "0edbbc23846073b39d000fe6865d9022d833b12dbe5d2adead7c5dd5f11d0d68"

VAL = "docs/validation/"
PROTOCOL = VAL + "V0_7_2_VALIDATION_PROTOCOL.md"
WP1 = VAL + "V0_7_2_WP1_FLOAT32_AUDIT.json"
WP2 = VAL + "V0_7_2_WP2_REGRESSION_CAP3_CAP4.json"
WP3 = VAL + "V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json"
REPORT = VAL + "V0_7_2_VALIDATION_REPORT.md"
SEEDS_10 = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]


def first40() -> str:
    lines = LEDGER.read_bytes().splitlines(keepends=True)
    return hashlib.sha256(b"".join(lines[:40])).hexdigest()


def checks(*paths: str) -> dict:
    return {p: sha256_file(ROOT / p) for p in paths}


def main() -> None:
    assert first40() == FIRST_40_SHA256, "lines 1-40 altered before append"
    existing = LEDGER.read_text(encoding="utf-8").splitlines()
    assert len(existing) == 40, f"expected 40 existing records, found {len(existing)}"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cpu1 = {"device": "cpu", "threads": 1}

    records = [
        LedgerRecord(
            experiment_id="v072_wp1_float32_numerical_behavioral_audit",
            architecture_version="v0.7.2",
            mechanisms_enabled=["K2_compartmental_adex", "DynamicSynapseV1_STP", "ThreeFactorSTDP_A5_bounded_step_subthreshold", "step_fast_CUDAGraph"],
            baseline="CPU float64 reference (vs CUDA float64, CPU float32, CUDA float32)",
            dataset_and_version="synthetic_precision_audit_k2_adex_and_cap3_microcircuit_v0.7.2",
            train_validation_test_split="Probe 1A: B=16, T=200 steps; Probe 1B: 80 train / 80 fresh ID / 80 fresh OOD per seed; Probe 1C: B=256/1024, T=100",
            random_seed=[201, 202, 203, 204, 205],
            hardware={"gpu_name": "NVIDIA GeForce RTX 5070", "torch_version": "2.11.0+cu128", "python_version": "3.14.4"},
            parameters={"probe_1b_modes": ["cpu_f64", "cuda_f64", "cpu_f32", "cuda_f32"], "a5_eta_eff": 0.04, "a5_e_clip": 2.0, "w_min": 0.05, "w_max": 2.0},
            training_budget={"probe_1b_seeds": 5, "train_trials_per_seed": 80},
            accuracy={
                "ref_id_acc_mean": 0.89,
                "ref_ood_acc_mean": 0.8975,
                "cuda_f64_all_gates_passed": True,
                "cpu_f32_all_gates_passed": False,
                "cuda_f32_all_gates_passed": False,
                "f32_bound_hit_diff_count": 179,
                "f32_bound_hit_diff_rate": 0.0559375,
                "probe_1a_f32_step_reset_window_max_mV": 64.96175437653643,
                "probe_1a_f32_step_spike_time_max_diff_ms": 0.36400143409018426,
                "probe_1c_B256_f32_batch50_wall_nsteps_s": 451334.2816542675,
                "mixed_precision_required": True,
            },
            learning_rate=0.04,
            memory={"device": "cpu_and_cuda"},
            compute={"total_wall_s": 4051.9236687000084},
            training_time=4051.9236687000084,
            energy={"cpu_energy_j": None},
            failure_conditions=[
                "cpu_f32_and_cuda_f32_failed_bound_hit_diff_gate (179 diffs, rate 0.0559375 > 0.02)",
                "float32_probe_1a_reset_window_voltage_excursions_and_spike_time_shifts (max |dV| 64.96 mV step / 21.33 mV step_fast; max dt_spike 0.364 / 0.384 ms)",
                "mixed_precision_required_but_not_implemented_or_audited_in_v0.7.2",
            ],
            result="CUDA float64 passed all 15 Probe 1B gates. CPU and CUDA float32 failed only bound_hit_diff (rate 0.0559375) with identical per-seed accuracy (mean abs diff 0.0). Probe 1C reproduced ~449k-452k nsteps/s for B=256 float32 under clean idle conditions; the v0.7.1 63,147 nsteps/s long-window figure is attributed to GPU contention (idle baseline 51.86 W vs 14.24 W start telemetry). Verdict: float64 for online plasticity; mixed precision required.",
            decision="Refine",
            artifact_checksums=checks(WP1, PROTOCOL, REPORT),
            recorded_at_utc=now,
        ),
        LedgerRecord(
            experiment_id="v072_wp2_cap3_a5_stdp_regression",
            architecture_version="v0.7.2",
            mechanisms_enabled=["ThreeFactorSTDP_A5_bounded_step_subthreshold", "DynamicSynapseV1_delayed_arrival"],
            baseline="v0.7.1 A5_Combined_A1_A3 (0.919 ID / 0.908 OOD, 10/10 seeds > 0.75)",
            dataset_and_version="synthetic_cap3_temporal_sequence_v0.7.2_fresh_streams_10seed",
            train_validation_test_split="80 train (seed+3100) / 40 val (seed+3200) / 80 fresh ID (seed+20300) / 80 fresh OOD (seed+20400)",
            random_seed=SEEDS_10,
            hardware=cpu1,
            parameters={"trainable_params": 8, "precision_modes": ["float64", "float32"]},
            training_budget={"seeds": 10, "precision_modes": 2},
            accuracy={
                "f64_fresh_id_mean": 0.91625,
                "f64_fresh_ood_mean": 0.8925000000000001,
                "f64_seeds_passed_075": 8,
                "f32_fresh_id_mean": 0.91625,
                "f32_fresh_ood_mean": 0.8925000000000001,
                "f32_seeds_passed_075": 8,
                "f32_vs_f64_max_abs_diff": 0.0,
                "f32_vs_f64_pass_agreement_count": 10,
            },
            learning_rate=0.04,
            memory={"device": "cpu_ram_minimal"},
            compute={"total_wall_s_wp2": 483.80700340001204},
            training_time=483.80700340001204,
            energy={"cpu_energy_j": None},
            failure_conditions=["seeds_105_and_106_fresh_ood_exactly_0.75_not_gt_0.75 (8/10 seeds passed; gate >= 8/10 met)"],
            result="A5 STDP regression on fresh held-out streams: fresh ID 0.91625, fresh OOD 0.8925, 8/10 seeds > 0.75 on both; float32 identical to float64 (max abs diff 0.0, 10/10 pass agreement). Passed.",
            decision="Retain",
            artifact_checksums=checks(WP2, PROTOCOL, REPORT),
            recorded_at_utc=now,
        ),
        LedgerRecord(
            experiment_id="v072_wp2_cap4_stp_adex_adaptation_regression",
            architecture_version="v0.7.2",
            mechanisms_enabled=["DynamicSynapseV1_STP_depression", "AdEx_somatic_adaptation", "UAN_STP_AdEx"],
            baseline="UAN_Fixed (steady-state post-shift 0.5)",
            dataset_and_version="synthetic_weber_fechner_background_shift_v0.7.2_fresh_streams_10seed",
            train_validation_test_split="fresh pre-shift calibration (seed+24100, 200 trials) / fresh pre+post shift test (seed+24200, 200 trials, 5 post-shift windows)",
            random_seed=SEEDS_10,
            hardware=cpu1,
            parameters={"UAN_STP_AdEx": 10, "UAN_Fixed": 6, "precision_modes": ["float64", "float32"]},
            training_budget={"seeds": 10, "conditions": 2, "precision_modes": 2},
            accuracy={
                "UAN_STP_AdEx_pre": 0.9875,
                "UAN_STP_AdEx_imm": 0.9,
                "UAN_STP_AdEx_ss": 0.9983333333333334,
                "UAN_STP_AdEx_cum_err": 0.0215,
                "UAN_STP_AdEx_rec_ms": 24.0,
                "UAN_STP_AdEx_seeds_recovered_080": 10,
                "UAN_Fixed_ss": 0.5,
                "f32_vs_f64_max_abs_diff_ss": 0.0,
            },
            learning_rate=0.0,
            memory={"device": "cpu_ram_minimal"},
            compute={"total_wall_s_wp2": 483.80700340001204},
            training_time=483.80700340001204,
            energy={"cpu_energy_j": None},
            failure_conditions=[],
            result="UAN_STP_AdEx regression on fresh streams: pre-shift 0.9875, immediate 0.900, steady-state 0.99833 (+0.49833 over UAN_Fixed 0.5), cumulative error 0.0215, 10/10 seeds recovered (mean 24.0 ms); float32 identical to float64. Passed.",
            decision="Retain",
            artifact_checksums=checks(WP2, PROTOCOL, REPORT),
            recorded_at_utc=now,
        ),
        LedgerRecord(
            experiment_id="v072_wp3_cap5_associative_learning_a5_retest",
            architecture_version="v0.7.2",
            mechanisms_enabled=["ThreeFactorSTDP_A5_bounded_step_subthreshold", "eligibility_traces_delayed_association"],
            baseline="UAN_Fixed, UAN_STP_Only, ParamMatched_Linear_8p, Conv_GRU_230p",
            dataset_and_version="synthetic_cap5_delayed_association_v0.7.0_definition_10seed",
            train_validation_test_split="60 train / 30 val / 60 test per delay (25, 50, 100 ms) per seed",
            random_seed=SEEDS_10,
            hardware={"device": "cpu (1-thread float64)", "precision_mode": "cpu_float64_verified_reference"},
            parameters={"UAN_ThreeFactor_STDP_A5": 8, "ParamMatched_Linear_8p": 8, "Conv_GRU_230p": 230},
            training_budget={"seeds": 10, "conditions": 5, "delays": 3},
            accuracy={
                "A5_acc_25ms": 0.9616666666666666,
                "A5_acc_50ms": 0.9516666666666665,
                "A5_acc_100ms": 0.9466666666666665,
                "A5_delay_sensitivity_25_minus_100": 0.015000000000000003,
                "ParamMatched_Linear_8p_acc_50ms": 0.9916666746139526,
                "ParamMatched_Linear_8p_acc_100ms": 0.9916666746139526,
                "UAN_Fixed_acc_50ms": 0.4950000000000001,
                "Conv_GRU_230p_acc_50ms": 0.5,
            },
            learning_rate=0.04,
            memory={"device": "cpu_ram_minimal"},
            compute={"A5_wall_s_10seeds": 2474.3630141999456, "total_wall_s_wp3": 2348.3947984999977},
            training_time=2474.3630141999456,
            energy={"cpu_energy_j": None},
            failure_conditions=["ParamMatched_Linear_8p_still_higher (0.9917 at 50/100 ms)", "Conv_GRU_230p_at_chance_0.5_under_campaign_budget"],
            result="A5 STDP delayed associative learning: 0.9617 (25 ms), 0.9517 (50 ms), 0.9467 (100 ms), 10/10 seeds >= 0.75 at every delay; passes >= 0.85 at 50 ms and >= 0.75 at 100 ms (v0.7.0 A0: 0.795 / 0.772 / 0.693).",
            decision="Retain",
            artifact_checksums=checks(WP3, PROTOCOL, REPORT),
            recorded_at_utc=now,
        ),
        LedgerRecord(
            experiment_id="v072_wp3_cap6_generalization_a5_retest",
            architecture_version="v0.7.2",
            mechanisms_enabled=["ThreeFactorSTDP_A5_bounded_step_subthreshold", "K2_v061_compartmental_profile"],
            baseline="ParamMatched_Linear_8p, Conv_MLP_130p, Conv_GRU_230p",
            dataset_and_version="synthetic_cap6_generalization_v0.7.0_definition_10seed",
            train_validation_test_split="80 clean train / 40 clean val / 60 ID test / 60 each OOD (jitter_4ms, dropout_30pct, rate_scale_1_5x)",
            random_seed=SEEDS_10,
            hardware={"device": "cpu (1-thread float64)", "precision_mode": "cpu_float64_verified_reference"},
            parameters={"UAN_ThreeFactor_STDP_A5": 8, "UAN_Full_Compartmental_A5": 8, "ParamMatched_Linear_8p": 8, "Conv_MLP_130p": 128, "Conv_GRU_230p": 230},
            training_budget={"seeds": 10, "conditions": 5},
            accuracy={
                "Full_A5_id": 0.9183333333333333,
                "Full_A5_mean_ood": 0.8538888888888889,
                "Full_A5_gap": 0.06444444444444444,
                "Full_A5_ood_jitter_4ms": 0.8983333333333332,
                "Full_A5_ood_dropout_30pct": 0.86,
                "Full_A5_ood_rate_scale_1_5x": 0.8033333333333333,
                "STDP_A5_id": 0.9216666666666666,
                "STDP_A5_mean_ood": 0.8511111111111113,
                "STDP_A5_gap": 0.07055555555555554,
                "ParamMatched_Linear_8p_id": 0.9899999976158143,
                "ParamMatched_Linear_8p_mean_ood": 0.9622222224871319,
                "ParamMatched_Linear_8p_gap": 0.027777775128682437,
            },
            learning_rate=0.04,
            memory={"device": "cpu_ram_minimal"},
            compute={"Full_A5_wall_s_10seeds": 979.0058109999809, "total_wall_s_wp3": 2348.3947984999977},
            training_time=979.0058109999809,
            energy={"cpu_energy_j": None},
            failure_conditions=["generalization_gap_exceeds_param_matched_baseline (0.0644 vs 0.0278)", "weakest_shift_rate_scale_1_5x (Full_A5 0.8033 vs ParamMatched_Linear_8p 0.9967)"],
            result="Best UAN UAN_Full_Compartmental_A5: ID 0.9183, mean OOD 0.8539 (>= 0.80 met), gap 0.0644 > ParamMatched_Linear_8p gap 0.0278 (gap criterion failed). Refine.",
            decision="Refine",
            artifact_checksums=checks(WP3, PROTOCOL, REPORT),
            recorded_at_utc=now,
        ),
        LedgerRecord(
            experiment_id="v072_wp3_cap7_stability_a5_retest",
            architecture_version="v0.7.2",
            mechanisms_enabled=["ThreeFactorSTDP_A5_bounded_step_subthreshold", "UAN_ThreeFactor_STDP_A5_Homeostatic"],
            baseline="UAN_Fixed, ParamMatched_Linear_8p, Conv_MLP_130p, Conv_GRU_230p",
            dataset_and_version="synthetic_cap7_continual_learning_v0.7.0_definition_10seed_2regimes",
            train_validation_test_split="60 Task 1 train / 60 Task 2 train / 40 Task 1 test / 40 Task 2 test per regime (partial_conflict, full_reversal) per seed",
            random_seed=SEEDS_10,
            hardware={"device": "cpu (1-thread float64)", "precision_mode": "cpu_float64_verified_reference"},
            parameters={"UAN_ThreeFactor_STDP_A5": 8, "UAN_ThreeFactor_STDP_A5_Homeostatic": 10, "ParamMatched_Linear_8p": 8, "Conv_MLP_130p": 128, "Conv_GRU_230p": 230},
            training_budget={"seeds": 10, "conditions": 6, "regimes": 2},
            accuracy={
                "partial_A5_t1_before": 0.835,
                "partial_A5_t2": 0.6199999999999999,
                "partial_A5_t1_after": 0.5850000000000001,
                "partial_A5_forgetting": 0.24999999999999994,
                "partial_A5_joint": 0.6024999999999999,
                "partial_ParamMatched_joint": 0.8900000035762787,
                "full_A5_t1_before": 0.835,
                "full_A5_t2": 0.7625,
                "full_A5_t1_after": 0.24499999999999997,
                "full_A5_forgetting": 0.59,
                "full_A5_joint": 0.50375,
                "full_ParamMatched_joint": 0.5,
                "partial_regime_passed": False,
                "full_regime_passed": True,
            },
            learning_rate=0.04,
            memory={"device": "cpu_ram_minimal"},
            compute={"total_wall_s_wp3": 2348.3947984999977},
            training_time=2348.3947984999977,
            energy={"cpu_energy_j": None},
            failure_conditions=[
                "partial_conflict_task2_acquisition_failed (A5 T2 0.62 < 0.70, 0/10 seeds; joint 0.6025 vs 0.8900); partial forgetting 0.25 not interpretable as stability",
                "full_reversal_catastrophic_forgetting (A5 T1 after 0.245, forgetting 0.59) despite narrow regime pass (joint 0.50375 vs 0.5)",
                "homeostatic_variant_did_not_repair (partial T2 0.5825, full T2 0.65)",
            ],
            result="Cap 7 with A5: partial_conflict failed (T2 0.6200, joint 0.6025 vs ParamMatched 0.8900); full_reversal regime passed narrowly (T2 0.7625, joint 0.5038 vs 0.5000) but with catastrophic forgetting 0.5900. Overall failed. Refine.",
            decision="Refine",
            artifact_checksums=checks(WP3, PROTOCOL, REPORT),
            recorded_at_utc=now,
        ),
    ]
    for rec in records:
        append_ledger_record(rec, LEDGER)
    assert first40() == FIRST_40_SHA256, "lines 1-40 altered after append"
    n = len(LEDGER.read_text(encoding="utf-8").splitlines())
    render_ledger_markdown(LEDGER, LEDGER_MD)
    print(f"appended {len(records)} records; total {n}; first40 {first40()}")


if __name__ == "__main__":
    main()
