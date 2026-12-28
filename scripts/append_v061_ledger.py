"""Append standardized v0.6.1 records to manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl.

Strictly preserves the first 19 v0.6.0 lines byte-for-byte (verified via SHA-256).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from unified_neuron_synapse.validation.ledger import (  # noqa: E402
    LedgerRecord,
    append_ledger_record,
    load_ledger,
    render_ledger_markdown,
    sha256_file,
)

EXPECTED_V060_SHA256 = "7dad263cfceb36cdb587ca8ae8defeeb1939dba718a18ea3f5684de62d5cf891"


def main() -> None:
    ledger_path = REPO_ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
    md_path = REPO_ROOT / "docs" / "validation" / "SCIENTIFIC_RESULTS_LEDGER.md"

    raw_lines = ledger_path.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= 19, f"Expected >= 19 lines, got {len(raw_lines)}"
    h19 = hashlib.sha256(b"".join(raw_lines[:19])).hexdigest()
    assert h19 == EXPECTED_V060_SHA256, f"v0.6.0 immutability check failed: {h19}"

    existing_ids = {r["experiment_id"] for r in load_ledger(ledger_path)}

    ga = json.loads((REPO_ROOT / "docs" / "validation" / "GATE_A_K2_CALIBRATION_v0.6.1.json").read_text(encoding="utf-8"))
    gb = json.loads((REPO_ROOT / "docs" / "validation" / "GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json").read_text(encoding="utf-8"))
    pr = json.loads((REPO_ROOT / "docs" / "validation" / "UAN_PROFILE_v0.6.1.json").read_text(encoding="utf-8"))

    ga_sha = sha256_file(REPO_ROOT / "docs" / "validation" / "GATE_A_K2_CALIBRATION_v0.6.1.json")
    k2_prof_sha = sha256_file(REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_k2_calibrated_v0.6.1.json")
    gb_sha = sha256_file(REPO_ROOT / "docs" / "validation" / "GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json")
    pr_sha = sha256_file(REPO_ROOT / "docs" / "validation" / "UAN_PROFILE_v0.6.1.json")
    proto_sha = sha256_file(REPO_ROOT / "docs" / "validation" / "V0_7_0_BENCHMARK_PROTOCOL.md")

    k2_cv = ga["train_only_55_donor_5fold_cv"]["K2_v061_calibrated"]
    dend_a = ga["spatially_segregated_dendritic_test"]["test_a_clustered_vs_distributed_nmda_ampa"]
    dend_b = ga["spatially_segregated_dendritic_test"]["test_b_on_branch_vs_off_branch_shunting"]

    b3 = gb["b3_delayed_arrival_stdp"]["conditions"]
    b4 = gb["b4_interference_followup"]["conditions"]

    new_records = [
        LedgerRecord(
            experiment_id="v061_gateA_k2_train_only_cv",
            architecture_version="v0.6.1",
            mechanisms_enabled=["K2_Compartmental_AdEx", "ais_only_spike_initiation", "dendritic_shunting_test"],
            baseline="P0_AdEx_v0.6.0 (55-donor CV loss=12.292, fi_mae=5.374 Hz)",
            dataset_and_version="Dalley2026_acute_human_L23_IT_259cells_67donors",
            train_validation_test_split="55 train donors (207 cells) 5-fold GroupKFold CV; 12 prior donors labeled previously_observed_diagnostic only",
            random_seed=26,
            hardware={"device": "cpu (float64 deterministic, 6 workers)"},
            parameters=ga["train_only_55_donor_5fold_cv"]["selected_k2_v061_hp"],
            training_budget={"cv_candidates": 36, "folds": 5, "dt_ms": 0.1, "adex_substeps": 8},
            accuracy={
                "cv_loss_v061": round(k2_cv["cv_loss_v061"], 4),
                "cv_fi_mae_hz": round(k2_cv["fi_mae_hz"], 4),
                "cv_adapt_mean_mae": round(k2_cv["adapt_mean_mae"], 4),
                "dendritic_shunting_selectivity_mV": round(dend_b["k2_shunting_selectivity_mV"], 3),
            },
            learning_rate="grid_search_train_only",
            memory={"peak_ram_mb": "cpu_batched"},
            compute={"sweeps_per_candidate": 207, "folds_with_adapt": k2_cv["folds_with_adapt"]},
            training_time=round(float(ga["total_wall_s"]), 2),
            energy="not_measured_cpu",
            failure_conditions=[
                "not_measured_no_local_nwb",
                "eyal_vs_gooch_cm_open",
                "fresh_independent_cohort_needed_for_confirmatory_k2_test",
            ],
            result=(
                f"Resolved K2 AIS under-firing strictly on 55 training donors (5/5 folds finite adapt; "
                f"CV fi_mae={k2_cv['fi_mae_hz']:.3f} Hz vs P0_AdEx 5.374 Hz; CV loss={k2_cv['cv_loss_v061']:.3f} vs P0 12.292). "
                f"Spatially segregated dendritic test: K2 shunting selectivity={dend_b['k2_shunting_selectivity_mV']:+.3f} mV, "
                f"clustered-distributed diff={dend_a['k2_peak_diff_mV']:+.3f} mV vs P0 0.000 mV."
            ),
            decision="Refine",
            artifact_checksums={
                "docs/validation/GATE_A_K2_CALIBRATION_v0.6.1.json": ga_sha,
                "configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json": k2_prof_sha,
            },
        ),
        LedgerRecord(
            experiment_id="v061_gateB_B3_stdp_delayed_arrival",
            architecture_version="v0.6.1",
            mechanisms_enabled=["K2_Compartmental_AdEx", "TsodyksMarkram_STP", "ThreeFactorSTDP_delayed_arrival"],
            baseline="v0.6.0 B3 STDP (0.500+/-0.000); ParamMatched_Linear_8p (1.000); Conv_GRU_194p (0.700)",
            dataset_and_version="synthetic_B3_sequence_v0.6.1 (orig + fresh shifted-onset held-out)",
            train_validation_test_split="40 train / 20 orig test + 30 fresh held-out test per seed",
            random_seed=list(range(101, 111)),
            hardware={"device": "cpu (float64 deterministic)"},
            parameters={"n_weights": 8, "delays_ms": [1.0, 19.0], "eta": 0.22, "tau_e_ms": 120.0},
            training_budget={"train_trials": 40, "seeds": 10},
            accuracy={
                "orig_10seed_mean": round(b3["UAN_ThreeFactor_STDP"]["seeds_10_orig"]["mean"], 4),
                "orig_10seed_sd": round(b3["UAN_ThreeFactor_STDP"]["seeds_10_orig"]["sd"], 4),
                "fresh_10seed_mean": round(b3["UAN_ThreeFactor_STDP"]["seeds_10_fresh"]["mean"], 4),
                "orig_3seed_mean": round(b3["UAN_ThreeFactor_STDP"]["seeds_3_orig"]["mean"], 4),
            },
            learning_rate=0.22,
            memory={"peak_ram_mb": "cpu_process_pool"},
            compute={"n_seeds": 10, "dt_ms": 0.5},
            training_time=round(float(b3["UAN_ThreeFactor_STDP"]["total_wall_s_10seeds"]), 2),
            energy="not_measured_cpu",
            failure_conditions=["silent_output_symmetry_deadlock_on_7_of_10_seeds"],
            result=(
                "Delayed-arrival STDP timing verified by 6 unit tests and unlocked genuine sequence learning on 3/10 seeds "
                "(seeds 104=1.00/1.00, 105=0.90/0.70, 110=0.90/0.97); 10-seed orig=0.630+/-0.211, fresh=0.617+/-0.203. "
                "7/10 seeds remained at 0.500 due to silent-output deadlock without homeostasis."
            ),
            decision="Refine",
            artifact_checksums={"docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json": gb_sha},
        ),
        LedgerRecord(
            experiment_id="v061_gateB_B3_param_matched_linear_8p",
            architecture_version="v0.6.1",
            mechanisms_enabled=["Linear_8p_early_late_window_SGD"],
            baseline="UAN_ThreeFactor_STDP (8 params)",
            dataset_and_version="synthetic_B3_sequence_v0.6.1",
            train_validation_test_split="40 train / 20 orig test + 30 fresh held-out test per seed",
            random_seed=list(range(101, 111)),
            hardware={"device": "cpu (float32)"},
            parameters={"n_params": 8},
            training_budget={"train_trials": 40, "seeds": 10},
            accuracy={
                "orig_10seed_mean": round(b3["ParamMatched_Linear_8p"]["seeds_10_orig"]["mean"], 4),
                "fresh_10seed_mean": round(b3["ParamMatched_Linear_8p"]["seeds_10_fresh"]["mean"], 4),
            },
            learning_rate=0.05,
            memory={"peak_ram_mb": "cpu_minimal"},
            compute={"n_seeds": 10},
            training_time=round(float(b3["ParamMatched_Linear_8p"]["total_wall_s_10seeds"]), 4),
            energy="not_measured_cpu",
            failure_conditions="none_observed",
            result="Parameter-matched 8-param linear readout on early/late windowed counts achieved 1.000+/-0.000 on both orig and fresh held-out sequences.",
            decision="Retain",
            artifact_checksums={"docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json": gb_sha},
        ),
        LedgerRecord(
            experiment_id="v061_gateB_B3_conventional_gru_194p",
            architecture_version="v0.6.1",
            mechanisms_enabled=["PyTorch_GRU_hidden6_Adam"],
            baseline="UAN_ThreeFactor_STDP (8 params)",
            dataset_and_version="synthetic_B3_sequence_v0.6.1",
            train_validation_test_split="40 train / 20 orig test + 30 fresh held-out test per seed",
            random_seed=list(range(101, 111)),
            hardware={"device": "cpu (float32)"},
            parameters={"n_params": 194},
            training_budget={"train_trials": 40, "seeds": 10},
            accuracy={
                "orig_10seed_mean": round(b3["Conventional_GRU_194p"]["seeds_10_orig"]["mean"], 4),
                "fresh_10seed_mean": round(b3["Conventional_GRU_194p"]["seeds_10_fresh"]["mean"], 4),
            },
            learning_rate=0.02,
            memory={"peak_ram_mb": "cpu_minimal"},
            compute={"n_seeds": 10},
            training_time=round(float(b3["Conventional_GRU_194p"]["total_wall_s_10seeds"]), 4),
            energy="not_measured_cpu",
            failure_conditions="high_seed_variance_at_40_trial_online_budget",
            result="194-param GRU reference on CPU achieved 0.700+/-0.258 across 10 seeds (orig and fresh).",
            decision="Retain",
            artifact_checksums={"docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json": gb_sha},
        ),
        LedgerRecord(
            experiment_id="v061_gateB_B4_interference_stdp",
            architecture_version="v0.6.1",
            mechanisms_enabled=["K2_Compartmental_AdEx", "TsodyksMarkram_STP", "ThreeFactorSTDP_delayed_arrival"],
            baseline="ParamMatched_Linear_8p (T2=0.940, Fgt=+0.775); Conv_GRU_230p",
            dataset_and_version="synthetic_B4_reversal_interference_v0.6.1 (shared_synapses_fraction=1.0)",
            train_validation_test_split="T1 40tr/20te -> T2 40tr/20te (zero replay, exact label reversal)",
            random_seed=list(range(101, 111)),
            hardware={"device": "cpu (float64 deterministic)"},
            parameters={"n_weights": 8, "shared_synapses_fraction": 1.0, "eta": 0.22},
            training_budget={"t1_trials": 40, "t2_trials": 40, "seeds": 10},
            accuracy={
                "acc_t1_before": round(b4["UAN_ThreeFactor_STDP"]["acc_t1_before_10"]["mean"], 4),
                "acc_t2": round(b4["UAN_ThreeFactor_STDP"]["acc_t2_10"]["mean"], 4),
                "acc_t1_after": round(b4["UAN_ThreeFactor_STDP"]["acc_t1_after_10"]["mean"], 4),
                "forgetting": round(b4["UAN_ThreeFactor_STDP"]["forgetting_10"]["mean"], 4),
            },
            learning_rate=0.22,
            memory={"peak_ram_mb": "cpu_process_pool"},
            compute={"n_seeds": 10},
            training_time=round(float(b4["UAN_ThreeFactor_STDP"]["total_wall_s_10seeds"]), 2),
            energy="not_measured_cpu",
            failure_conditions=["plasticity_rigidity_failed_to_learn_task2_acc_0.295"],
            result=(
                "Under genuine 100%-shared reversal interference, UAN_ThreeFactor_STDP learned T1 (0.765) but FAILED to learn T2 (0.295) "
                "due to silent-neuron rigidity after T1 drove opposing weights to w_min=0.05 (Forgetting=+0.045+/-0.142). No retention advantage claimed."
            ),
            decision="Refine",
            artifact_checksums={"docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json": gb_sha},
        ),
        LedgerRecord(
            experiment_id="v061_gateB_B4_interference_param_matched_8p",
            architecture_version="v0.6.1",
            mechanisms_enabled=["Linear_8p_SGD_zero_replay"],
            baseline="UAN_ThreeFactor_STDP (8 params)",
            dataset_and_version="synthetic_B4_reversal_interference_v0.6.1 (shared_synapses_fraction=1.0)",
            train_validation_test_split="T1 40tr/20te -> T2 40tr/20te (zero replay, exact label reversal)",
            random_seed=list(range(101, 111)),
            hardware={"device": "cpu (float32)"},
            parameters={"n_params": 8, "shared_synapses_fraction": 1.0},
            training_budget={"t1_trials": 40, "t2_trials": 40, "seeds": 10},
            accuracy={
                "acc_t1_before": round(b4["ParamMatched_Linear_8p"]["acc_t1_before_10"]["mean"], 4),
                "acc_t2": round(b4["ParamMatched_Linear_8p"]["acc_t2_10"]["mean"], 4),
                "acc_t1_after": round(b4["ParamMatched_Linear_8p"]["acc_t1_after_10"]["mean"], 4),
                "forgetting": round(b4["ParamMatched_Linear_8p"]["forgetting_10"]["mean"], 4),
            },
            learning_rate=0.05,
            memory={"peak_ram_mb": "cpu_minimal"},
            compute={"n_seeds": 10},
            training_time=round(float(b4["ParamMatched_Linear_8p"]["total_wall_s_10seeds"]), 4),
            energy="not_measured_cpu",
            failure_conditions=["catastrophic_forgetting_under_reversal"],
            result="8-param linear baseline learned both T1 (0.910) and T2 (0.940) and exhibited classic catastrophic forgetting (T1_after=0.135, Forgetting=+0.775+/-0.167).",
            decision="Retain",
            artifact_checksums={"docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json": gb_sha},
        ),
        LedgerRecord(
            experiment_id="v061_gateB_B4_interference_conventional_gru_230p",
            architecture_version="v0.6.1",
            mechanisms_enabled=["PyTorch_GRU_hidden6_Adam_zero_replay"],
            baseline="UAN_ThreeFactor_STDP (8 params)",
            dataset_and_version="synthetic_B4_reversal_interference_v0.6.1 (shared_synapses_fraction=1.0)",
            train_validation_test_split="T1 40tr/20te -> T2 40tr/20te (zero replay, exact label reversal)",
            random_seed=list(range(101, 111)),
            hardware={"device": "cpu (float32)"},
            parameters={"n_params": 230, "shared_synapses_fraction": 1.0},
            training_budget={"t1_trials": 40, "t2_trials": 40, "seeds": 10},
            accuracy={
                "acc_t1_before": round(b4["Conventional_GRU_230p"]["acc_t1_before_10"]["mean"], 4),
                "acc_t2": round(b4["Conventional_GRU_230p"]["acc_t2_10"]["mean"], 4),
                "acc_t1_after": round(b4["Conventional_GRU_230p"]["acc_t1_after_10"]["mean"], 4),
                "forgetting": round(b4["Conventional_GRU_230p"]["forgetting_10"]["mean"], 4),
            },
            learning_rate=0.02,
            memory={"peak_ram_mb": "cpu_minimal"},
            compute={"n_seeds": 10},
            training_time=round(float(b4["Conventional_GRU_230p"]["total_wall_s_10seeds"]), 4),
            energy="not_measured_cpu",
            failure_conditions=["underfits_40_trial_online_budget"],
            result="230-param GRU underfit the 40-trial online budget (T1b=0.575, T2=0.500, T1a=0.500, Fgt=+0.075+/-0.111).",
            decision="Refine",
            artifact_checksums={"docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json": gb_sha},
        ),
        LedgerRecord(
            experiment_id="v061_profile_uan_cpu_vs_cuda",
            architecture_version="v0.6.1",
            mechanisms_enabled=["MicrocircuitNetworkV1_cProfile", "UnifiedNeuronV1_batched_CPU_CUDA"],
            baseline="Scalar MicrocircuitNetworkV1 CPU (2381.4 neuron-steps/s)",
            dataset_and_version="synthetic_profiling_workload_v0.6.1",
            train_validation_test_split="N/A (runtime profiling)",
            random_seed=0,
            hardware=pr["hardware"],
            parameters={"batch_sizes": [1, 16, 64, 256], "dt_ms": 0.5, "adex_substeps": 4},
            training_budget={"profile_steps": 800, "bench_steps": 400},
            accuracy={
                "cpu_f64_B256_speedup": pr["batched_k2_benchmarks"]["cpu_float64"][-1]["speedup_vs_scalar_microcircuit_cpu"],
                "cpu_f32_B256_speedup": pr["batched_k2_benchmarks"]["cpu_float32"][-1]["speedup_vs_scalar_microcircuit_cpu"],
                "cuda_f64_B256_speedup": pr["batched_k2_benchmarks"]["cuda_float64"][-1]["speedup_vs_scalar_microcircuit_cpu"],
            },
            learning_rate=0.0,
            memory={
                "cpu_f64_B256_rss_mb": pr["batched_k2_benchmarks"]["cpu_float64"][-1]["rss_mb"],
                "cuda_f64_B256_vram_mb": pr["batched_k2_benchmarks"]["cuda_float64"][-1]["peak_vram_mb"],
            },
            compute={"scalar_ms_per_step": round(pr["scalar_microcircuit_cpu_profile"]["ms_per_step"], 3)},
            training_time=round(float(pr["scalar_microcircuit_cpu_profile"]["wall_s"]), 3),
            energy="not_measured_cpu_vs_gpu_boundary_preserved",
            failure_conditions=["naive_cuda_loop_host_sync_bound_9.4x_slower_than_batched_cpu"],
            result=(
                "Batched CPU B=256 achieved 67.1x (float64) and 74.7x (float32) speedup over scalar MicrocircuitNetworkV1 CPU; "
                "naive Python-loop CUDA B=256 was 9.4x slower than batched CPU due to per-step host syncs. Protocol frozen for v0.7.0."
            ),
            decision="Retain",
            artifact_checksums={
                "docs/validation/UAN_PROFILE_v0.6.1.json": pr_sha,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": proto_sha,
            },
        ),
    ]

    appended = 0
    for rec in new_records:
        if rec.experiment_id not in existing_ids:
            append_ledger_record(rec, ledger_path)
            appended += 1

    render_ledger_markdown(ledger_path, md_path)

    # Final byte-for-byte immutability verification of v0.6.0's first 19 lines
    after_lines = ledger_path.read_bytes().splitlines(keepends=True)
    h19_after = hashlib.sha256(b"".join(after_lines[:19])).hexdigest()
    assert h19_after == EXPECTED_V060_SHA256, f"v0.6.0 immutability violated after append: {h19_after}"
    print(f"Appended {appended} v0.6.1 records (total={len(after_lines)}); first 19 v0.6.0 lines SHA-256 VERIFIED: {h19_after}")


if __name__ == "__main__":
    main()
