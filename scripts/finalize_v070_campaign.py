"""Finalize v0.7.0 Seven-Capability Campaign: verify immutability, append ledger records, and render report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from unified_neuron_synapse.validation.ledger import (
    LedgerRecord,
    append_ledger_record,
    load_ledger,
    render_ledger_markdown,
    sha256_file,
)

ROOT = Path(__file__).resolve().parent.parent
VAL = ROOT / "docs" / "validation"
LEDGER_PATH = ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
LEDGER_MD_PATH = VAL / "SCIENTIFIC_RESULTS_LEDGER.md"
REPORT_MD_PATH = VAL / "V0_7_0_CAMPAIGN_REPORT.md"
PREFLIGHT_PATH = VAL / "V0_7_0_PREFLIGHT_SNAPSHOT.json"

SEEDS_10 = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]


def verify_immutability(preflight: Dict[str, Any]) -> None:
    checks = preflight["immutable_artifact_checksums_sha256"]
    for rel, expected in checks.items():
        if rel.endswith("_first_19_lines") or rel.endswith("_first_27_lines") or rel.endswith("_line_count"):
            continue
        p = ROOT / rel
        assert p.exists(), f"Missing immutable artifact: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"Immutability violated for {rel}: {actual} != {expected}"

    raw_lines = LEDGER_PATH.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= 27, f"Expected >= 27 ledger lines, found {len(raw_lines)}"
    h19 = hashlib.sha256(b"".join(raw_lines[:19])).hexdigest()
    h27 = hashlib.sha256(b"".join(raw_lines[:27])).hexdigest()
    assert h19 == checks["manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl_first_19_lines"], "First 19 ledger lines altered!"
    assert h27 == checks["manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl_first_27_lines"], "First 27 ledger lines altered!"


def fmt_ms(d: Dict[str, Any], nd: int = 3) -> str:
    return f"{d['mean']:.{nd}f} +/- {d['sd']:.{nd}f}"


def main() -> None:
    preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    verify_immutability(preflight)

    d124 = json.loads((VAL / "V0_7_0_CAPS_1_2_4_RT.json").read_text(encoding="utf-8"))
    cap1 = d124["1_signal_integration"]
    cap2 = d124["2_selective_processing"]
    cap4 = d124["4_adaptation"]
    rt = d124["runtime_benchmark"]
    cap3 = json.loads((VAL / "V0_7_0_CAP3.json").read_text(encoding="utf-8"))
    cap5 = json.loads((VAL / "V0_7_0_CAP5.json").read_text(encoding="utf-8"))
    cap6 = json.loads((VAL / "V0_7_0_CAP6.json").read_text(encoding="utf-8"))
    cap7 = json.loads((VAL / "V0_7_0_CAP7.json").read_text(encoding="utf-8"))

    for name, c in [("cap1", cap1), ("cap2", cap2), ("cap3", cap3), ("cap4", cap4), ("cap5", cap5), ("cap6", cap6), ("cap7", cap7)]:
        assert c["split"]["seeds"] == SEEDS_10, f"{name} seeds mismatch: {c['split']['seeds']}"

    h_proto = sha256_file(VAL / "V0_7_0_BENCHMARK_PROTOCOL.md")
    h_pre = sha256_file(PREFLIGHT_PATH)
    h_err = sha256_file(VAL / "ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md")
    h_124 = sha256_file(VAL / "V0_7_0_CAPS_1_2_4_RT.json")
    h_c3 = sha256_file(VAL / "V0_7_0_CAP3.json")
    h_c5 = sha256_file(VAL / "V0_7_0_CAP5.json")
    h_c6 = sha256_file(VAL / "V0_7_0_CAP6.json")
    h_c7 = sha256_file(VAL / "V0_7_0_CAP7.json")

    hw_cpu = {"device": "cpu", "threads_per_worker": 1, "dtype_uan": "float64", "dtype_baselines": "float32"}
    hw_rt = {"cpu_threads": rt["cpu"]["UAN_K2_batched_float64"]["threads"], "cuda_device": "NVIDIA GeForce RTX 5070"}

    existing_ids = {r["experiment_id"] for r in load_ledger(LEDGER_PATH)}

    c1_k2 = cap1["conditions"]["K2_v061_Calibrated"]
    c1_p0 = cap1["conditions"]["P0_AdEx"]
    c1_pm = cap1["conditions"]["ParamMatched_MLP_16p"]
    c1_cv = cap1["conditions"]["Conv_MLP_128p"]

    c2_mod = cap2["conditions"]["UAN_VIP_SST_Pyr_Modulated"]
    c2_no = cap2["conditions"]["UAN_No_Modulation"]
    c2_pm = cap2["conditions"]["ParamMatched_GatedLinear_10p"]
    c2_cv = cap2["conditions"]["Conv_GRU_248p"]

    c3_stdp = cap3["conditions"]["UAN_ThreeFactor_STDP"]
    c3_hom = cap3["conditions"]["UAN_ThreeFactor_STDP_Homeostatic"]
    c3_pm = cap3["conditions"]["ParamMatched_Linear_8p"]
    c3_cv = cap3["conditions"]["Conv_GRU_194p"]

    c4_stp = cap4["conditions"]["UAN_STP_AdEx"]
    c4_fix = cap4["conditions"]["UAN_Fixed"]
    c4_lif = cap4["conditions"]["P0_LIF"]
    c4_pm = cap4["conditions"]["ParamMatched_MLP_7p"]
    c4_cv = cap4["conditions"]["Conv_GRU_194p"]

    c5_stdp = cap5["conditions"]["UAN_ThreeFactor_STDP"]
    c5_pm = cap5["conditions"]["ParamMatched_Linear_8p"]
    c5_cv = cap5["conditions"]["Conv_GRU_230p"]

    c6_stdp = cap6["conditions"]["UAN_ThreeFactor_STDP"]
    c6_full = cap6["conditions"]["UAN_Full_Compartmental"]
    c6_pm = cap6["conditions"]["ParamMatched_Linear_8p"]
    c6_mlp = cap6["conditions"]["Conv_MLP_130p"]
    c6_gru = cap6["conditions"]["Conv_GRU_230p"]

    c7p_stdp = cap7["regimes"]["partial_conflict"]["conditions"]["UAN_ThreeFactor_STDP"]
    c7p_pm = cap7["regimes"]["partial_conflict"]["conditions"]["ParamMatched_Linear_8p"]
    c7f_stdp = cap7["regimes"]["full_reversal"]["conditions"]["UAN_ThreeFactor_STDP"]
    c7f_pm = cap7["regimes"]["full_reversal"]["conditions"]["ParamMatched_Linear_8p"]

    new_records: List[LedgerRecord] = [
        LedgerRecord(
            experiment_id="v070_cap1_signal_integration",
            architecture_version="v0.7.0",
            mechanisms_enabled=["K2_v061_calibrated_compartmental", "AMPA_NMDA_coincidence", "branch_specific_GABA_A_shunting"],
            baseline="P0_AdEx; ParamMatched_MLP_16p; Conv_MLP_128p",
            dataset_and_version="synthetic_cap1_spatial_integration_v0.7.0",
            train_validation_test_split="80 train / 40 val / 80 test (10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "K2_trainable": c1_k2["trainable_params"], "K2_total": c1_k2["total_params"], "K2_edges": c1_k2["directed_edges"],
                "P0_total": c1_p0["total_params"], "ParamMatched_MLP": c1_pm["total_params"], "Conv_MLP": c1_cv["total_params"],
            },
            training_budget={"train_trials": 80, "val_trials": 40, "test_trials": 80, "seeds": 10},
            accuracy={
                "K2_test_acc": round(c1_k2["test_acc"]["mean"], 4),
                "P0_AdEx_test_acc": round(c1_p0["test_acc"]["mean"], 4),
                "K2_margin_mV": round(c1_k2["branch_selectivity_margin_mv"]["mean"], 3),
                "ParamMatched_MLP_16p": round(c1_pm["test_acc"]["mean"], 4),
            },
            learning_rate=0.0,
            memory={"note": "batched_cpu_float64_within_process_rss"},
            compute={"K2_wall_s_10seeds": round(c1_k2["total_wall_s_10seeds"], 3), "P0_wall_s_10seeds": round(c1_p0["total_wall_s_10seeds"], 3)},
            training_time=round(c1_k2["total_wall_s_10seeds"], 3),
            energy="not_measured_cpu_boundary",
            failure_conditions="none_on_synthetic_spatial_task; somatic_current_clamp_reference_remains_P0_AdEx",
            result=(
                f"PASS (Retain): K2_v061_Calibrated achieved {fmt_ms(c1_k2['test_acc'])} test accuracy "
                f"(branch selectivity margin {fmt_ms(c1_k2['branch_selectivity_margin_mv'])} mV) vs P0_AdEx "
                f"{fmt_ms(c1_p0['test_acc'])} (delta +{cap1['delta_k2_minus_p0']:.4f} >= +0.15), "
                f"ParamMatched_MLP_16p {fmt_ms(c1_pm['test_acc'])}, Conv_MLP_128p {fmt_ms(c1_cv['test_acc'])}. "
                f"Reported separately from human somatic current-clamp CV."
            ),
            decision=cap1["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAPS_1_2_4_RT.json": h_124,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": h_proto,
            },
        ),
        LedgerRecord(
            experiment_id="v070_cap2_selective_processing",
            architecture_version="v0.7.0",
            mechanisms_enabled=["OP4a_modulation", "OP4b_VIP_SST_Pyr_disinhibition", "K2_dendritic_gating"],
            baseline="UAN_No_Modulation; ParamMatched_GatedLinear_10p; Conv_GRU_248p",
            dataset_and_version="synthetic_cap2_context_gated_2stream_v0.7.0",
            train_validation_test_split="60 train / 30 val / 60 test (10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "UAN_Mod_trainable": c2_mod["trainable_params"], "UAN_Mod_total": c2_mod["total_params"], "UAN_Mod_edges": c2_mod["directed_edges"],
                "UAN_NoMod_total": c2_no["total_params"], "ParamMatched_GatedLinear": c2_pm["total_params"], "Conv_GRU": c2_cv["total_params"],
            },
            training_budget={"train_trials": 60, "val_trials": 30, "test_trials": 60, "seeds": 10},
            accuracy={
                "UAN_Mod_acc": round(c2_mod["test_acc"]["mean"], 4),
                "UAN_NoMod_acc": round(c2_no["test_acc"]["mean"], 4),
                "UAN_Mod_snr_dB": round(c2_mod["snr_gain_db"]["mean"], 3),
                "ParamMatched_GatedLinear_10p": round(c2_pm["test_acc"]["mean"], 4),
            },
            learning_rate=0.0,
            memory={"note": "batched_cpu_float64_within_process_rss"},
            compute={"UAN_Mod_wall_s_10seeds": round(c2_mod["total_wall_s_10seeds"], 3), "ParamMatched_wall_s_10seeds": round(c2_pm["total_wall_s_10seeds"], 3)},
            training_time=round(c2_mod["total_wall_s_10seeds"], 3),
            energy="not_measured_cpu_boundary",
            failure_conditions="none_against_preregistered_gate; below_ParamMatched_GatedLinear_10p_0.9917",
            result=(
                f"PASS (Retain): UAN_VIP_SST_Pyr_Modulated achieved {fmt_ms(c2_mod['test_acc'])} "
                f"(SNR gain {fmt_ms(c2_mod['snr_gain_db'])} dB) vs UAN_No_Modulation {fmt_ms(c2_no['test_acc'])} "
                f"(delta +{cap2['delta_mod_minus_nomod']:.4f} >= +0.10), ParamMatched_GatedLinear_10p "
                f"{fmt_ms(c2_pm['test_acc'])}, Conv_GRU_248p {fmt_ms(c2_cv['test_acc'])}."
            ),
            decision=cap2["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAPS_1_2_4_RT.json": h_124,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": h_proto,
            },
        ),
        LedgerRecord(
            experiment_id="v070_cap3_temporal_learning",
            architecture_version="v0.7.0",
            mechanisms_enabled=["delayed_arrival_ThreeFactorSTDP", "STP", "homeostatic_threshold_variant"],
            baseline="UAN_Fixed; UAN_STP_Only; ParamMatched_Linear_8p; Conv_GRU_194p",
            dataset_and_version="synthetic_cap3_sequence_order_v0.7.0",
            train_validation_test_split="80 train / 40 val / 80 ID test / 80 shifted-OOD test (10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "UAN_STDP_trainable": c3_stdp["trainable_params"], "UAN_STDP_edges": c3_stdp["directed_edges"],
                "UAN_Homeo_trainable": c3_hom["trainable_params"], "ParamMatched_Linear": c3_pm["total_params"], "Conv_GRU": c3_cv["total_params"],
            },
            training_budget={"train_trials": 80, "val_trials": 40, "test_trials": 80, "shifted_ood_trials": 80, "seeds": 10},
            accuracy={
                "UAN_STDP_id": round(c3_stdp["test_acc"]["mean"], 4),
                "UAN_STDP_ood": round(c3_stdp["shifted_ood_acc"]["mean"], 4),
                "UAN_Homeo_id": round(c3_hom["test_acc"]["mean"], 4),
                "ParamMatched_Linear_8p": round(c3_pm["test_acc"]["mean"], 4),
            },
            learning_rate=0.05,
            memory={"note": "scalar_cpu_float64_per_seed_workers"},
            compute={"UAN_STDP_wall_s_10seeds": round(c3_stdp["total_wall_s_10seeds"], 2), "UAN_Homeo_wall_s_10seeds": round(c3_hom["total_wall_s_10seeds"], 2)},
            training_time=round(c3_stdp["total_wall_s_10seeds"], 2),
            energy="not_measured_cpu_boundary",
            failure_conditions=[
                "silent_output_deadlock_9_of_10_seeds_STDP",
                "homeostatic_variant_0_of_10_seeds_gt_0.75",
                "failed_preregistered_threshold_0.85_and_8_of_10_gt_0.75",
            ],
            result=(
                f"FAIL (Reject): UAN_ThreeFactor_STDP scored {fmt_ms(c3_stdp['test_acc'])} ID / {fmt_ms(c3_stdp['shifted_ood_acc'])} OOD "
                f"({c3_stdp['seeds_gt_075_id']}/10 seeds > 0.75); UAN_ThreeFactor_STDP_Homeostatic scored "
                f"{fmt_ms(c3_hom['test_acc'])} ID / {fmt_ms(c3_hom['shifted_ood_acc'])} OOD ({c3_hom['seeds_gt_075_id']}/10 > 0.75). "
                f"ParamMatched_Linear_8p scored {fmt_ms(c3_pm['test_acc'])} ID / {fmt_ms(c3_pm['shifted_ood_acc'])} OOD; "
                f"Conv_GRU_194p scored {fmt_ms(c3_cv['test_acc'])}."
            ),
            decision=cap3["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAP3.json": h_c3,
                "docs/validation/ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md": h_err,
            },
        ),
        LedgerRecord(
            experiment_id="v070_cap4_adaptation",
            architecture_version="v0.7.0",
            mechanisms_enabled=["Tsodyks_Markram_STP", "AdEx_spike_frequency_adaptation"],
            baseline="P0_LIF; UAN_Fixed; ParamMatched_MLP_7p; Conv_GRU_194p",
            dataset_and_version="synthetic_cap4_3x_rate_shift_v0.7.0",
            train_validation_test_split="60 train / 40 pre-shift test / 40 post-shift test (10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "UAN_STP_AdEx_total": c4_stp["total_params"], "UAN_STP_AdEx_edges": c4_stp["directed_edges"],
                "UAN_Fixed_total": c4_fix["total_params"], "P0_LIF_total": c4_lif["total_params"],
                "ParamMatched_MLP": c4_pm["total_params"], "Conv_GRU": c4_cv["total_params"],
            },
            training_budget={"train_trials": 60, "pre_shift_test": 40, "post_shift_test": 40, "seeds": 10},
            accuracy={
                "UAN_STP_AdEx_post": round(c4_stp["post_shift_acc"]["mean"], 4),
                "UAN_Fixed_post": round(c4_fix["post_shift_acc"]["mean"], 4),
                "P0_LIF_post": round(c4_lif["post_shift_acc"]["mean"], 4),
                "Conv_GRU_194p_post": round(c4_cv["post_shift_acc"]["mean"], 4),
            },
            learning_rate=0.0,
            memory={"note": "batched_cpu_float64_within_process_rss"},
            compute={"UAN_STP_AdEx_wall_s_10seeds": round(c4_stp["total_wall_s_10seeds"], 3)},
            training_time=round(c4_stp["total_wall_s_10seeds"], 3),
            energy="not_measured_cpu_boundary",
            failure_conditions=["over_depression_and_adaptation_collapse_to_chance_0.500", "negative_delta_minus_0.4875_vs_UAN_Fixed"],
            result=(
                f"FAIL (Reject): UAN_STP_AdEx collapsed to {fmt_ms(c4_stp['post_shift_acc'])} post-shift "
                f"(pre-shift {fmt_ms(c4_stp['pre_shift_acc'])}) vs unadapted UAN_Fixed {fmt_ms(c4_fix['post_shift_acc'])} "
                f"and P0_LIF {fmt_ms(c4_lif['post_shift_acc'])} (delta {cap4['delta_over_best_null']:+.4f}). "
                f"ParamMatched_MLP_7p scored {fmt_ms(c4_pm['post_shift_acc'])}, Conv_GRU_194p {fmt_ms(c4_cv['post_shift_acc'])}."
            ),
            decision=cap4["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAPS_1_2_4_RT.json": h_124,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": h_proto,
            },
        ),
        LedgerRecord(
            experiment_id="v070_cap5_associative_learning",
            architecture_version="v0.7.0",
            mechanisms_enabled=["ThreeFactorSTDP_eligibility_trace", "explicit_trial_end_delta"],
            baseline="UAN_Fixed; UAN_STP_Only; ParamMatched_Linear_8p; Conv_GRU_230p",
            dataset_and_version="synthetic_cap5_delayed_credit_assignment_25_50_100ms_v0.7.0",
            train_validation_test_split="60 train / 30 val / 60 test per gap (25, 50, 100 ms; 10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "UAN_STDP_trainable": c5_stdp["trainable_params"], "UAN_STDP_edges": c5_stdp["directed_edges"],
                "ParamMatched_Linear": c5_pm["total_params"], "Conv_GRU": c5_cv["total_params"],
            },
            training_budget={"train_trials": 60, "val_trials": 30, "test_trials": 60, "gaps_ms": [25, 50, 100], "seeds": 10},
            accuracy={
                "UAN_STDP_25ms": round(c5_stdp["acc_25ms"]["mean"], 4),
                "UAN_STDP_50ms": round(c5_stdp["acc_50ms"]["mean"], 4),
                "UAN_STDP_100ms": round(c5_stdp["acc_100ms"]["mean"], 4),
                "ParamMatched_Linear_50ms": round(c5_pm["acc_50ms"]["mean"], 4),
            },
            learning_rate=0.05,
            memory={"note": "scalar_cpu_float64_per_seed_workers"},
            compute={"UAN_STDP_wall_s_10seeds": round(c5_stdp["total_wall_s_10seeds"], 2)},
            training_time=round(c5_stdp["total_wall_s_10seeds"], 2),
            energy="not_measured_cpu_boundary",
            failure_conditions=["below_0.85_at_50ms_and_0.75_at_100ms_high_seed_variance"],
            result=(
                f"FAIL (Refine): UAN_ThreeFactor_STDP demonstrated genuine delayed credit assignment above fixed/STP-only "
                f"ablations ({fmt_ms(c5_stdp['acc_25ms'])} @ 25ms, {fmt_ms(c5_stdp['acc_50ms'])} @ 50ms, "
                f"{fmt_ms(c5_stdp['acc_100ms'])} @ 100ms), but missed preregistered >=0.85@50ms and >=0.75@100ms gates. "
                f"ParamMatched_Linear_8p scored {fmt_ms(c5_pm['acc_50ms'])} @ 50ms and {fmt_ms(c5_pm['acc_100ms'])} @ 100ms; "
                f"Conv_GRU_230p stayed at {fmt_ms(c5_cv['acc_50ms'])}."
            ),
            decision=cap5["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAP5.json": h_c5,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": h_proto,
            },
        ),
        LedgerRecord(
            experiment_id="v070_cap6_generalization",
            architecture_version="v0.7.0",
            mechanisms_enabled=["ThreeFactorSTDP", "K2_compartmental_comparison"],
            baseline="ParamMatched_Linear_8p; Conv_MLP_130p(128p); Conv_GRU_230p",
            dataset_and_version="synthetic_cap6_ood_jitter_dropout_ratescale_v0.7.0",
            train_validation_test_split="80 clean train / 40 clean val / 60 ID test / 3x60 OOD test (10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "UAN_STDP_trainable": c6_stdp["trainable_params"], "UAN_Full_trainable": c6_full["trainable_params"],
                "ParamMatched_Linear": c6_pm["total_params"], "Conv_MLP_actual": c6_mlp["total_params"], "Conv_GRU": c6_gru["total_params"],
            },
            training_budget={"train_clean": 80, "val_clean": 40, "test_id": 60, "test_ood_each": 60, "seeds": 10},
            accuracy={
                "UAN_STDP_ood": round(c6_stdp["mean_ood_acc"]["mean"], 4),
                "UAN_STDP_gap": round(c6_stdp["degradation_gap"]["mean"], 4),
                "UAN_Full_ood": round(c6_full["mean_ood_acc"]["mean"], 4),
                "ParamMatched_Linear_ood": round(c6_pm["mean_ood_acc"]["mean"], 4),
            },
            learning_rate=0.05,
            memory={"note": "scalar_cpu_float64_per_seed_workers"},
            compute={"UAN_STDP_wall_s_10seeds": round(c6_stdp["total_wall_s_10seeds"], 2), "UAN_Full_wall_s_10seeds": round(c6_full["total_wall_s_10seeds"], 2)},
            training_time=round(c6_stdp["total_wall_s_10seeds"], 2),
            energy="not_measured_cpu_boundary",
            failure_conditions=["ood_accuracy_0.7344_below_0.80_gate", "degradation_gap_0.0322_exceeds_param_matched_0.0278"],
            result=(
                f"FAIL (Refine): UAN_ThreeFactor_STDP scored {fmt_ms(c6_stdp['mean_ood_acc'])} mean OOD "
                f"(ID {fmt_ms(c6_stdp['id_acc'])}, gap {fmt_ms(c6_stdp['degradation_gap'])}) and UAN_Full_Compartmental "
                f"scored {fmt_ms(c6_full['mean_ood_acc'])} OOD (gap {fmt_ms(c6_full['degradation_gap'])}), below >=0.80 OOD "
                f"and ParamMatched_Linear_8p ({fmt_ms(c6_pm['mean_ood_acc'])}, gap {fmt_ms(c6_pm['degradation_gap'])})."
            ),
            decision=cap6["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAP6.json": h_c6,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": h_proto,
            },
        ),
        LedgerRecord(
            experiment_id="v070_cap7_stability",
            architecture_version="v0.7.0",
            mechanisms_enabled=["ThreeFactorSTDP_online_zero_replay"],
            baseline="UAN_Fixed; UAN_STP_Only; ParamMatched_Linear_8p; Conv_MLP_130p(128p); Conv_GRU_230p",
            dataset_and_version="synthetic_cap7_shared_synapse_partial_and_full_reversal_v0.7.0",
            train_validation_test_split="T1 60tr/40te -> T2 60tr/40te (zero replay; partial_conflict & full_reversal; 10 seeds [101..110])",
            random_seed=SEEDS_10,
            hardware=hw_cpu,
            parameters={
                "UAN_STDP_trainable": c7f_stdp["trainable_params"], "UAN_STDP_edges": c7f_stdp["directed_edges"],
                "ParamMatched_Linear": c7f_pm["total_params"], "Conv_MLP_actual": 128, "Conv_GRU": 230,
            },
            training_budget={"t1_train": 60, "t2_train": 60, "t1_test": 40, "t2_test": 40, "seeds": 10},
            accuracy={
                "UAN_partial_T2": round(c7p_stdp["acc_t2"]["mean"], 4),
                "UAN_partial_joint": round(c7p_stdp["joint_score"]["mean"], 4),
                "UAN_full_T2": round(c7f_stdp["acc_t2"]["mean"], 4),
                "UAN_full_joint": round(c7f_stdp["joint_score"]["mean"], 4),
            },
            learning_rate=0.05,
            memory={"note": "scalar_cpu_float64_per_seed_workers"},
            compute={"UAN_partial_wall_s": round(c7p_stdp["total_wall_s_10seeds"], 2), "UAN_full_wall_s": round(c7f_stdp["total_wall_s_10seeds"], 2)},
            training_time=round(c7p_stdp["total_wall_s_10seeds"] + c7f_stdp["total_wall_s_10seeds"], 2),
            energy="not_measured_cpu_boundary",
            failure_conditions=[
                "failed_Acc_T2_ge_0.70_acquisition_gate_in_both_regimes",
                "plasticity_rigidity_deadlock_zero_forgetting_is_not_retention",
                "joint_score_below_ParamMatched_Linear_8p_in_both_regimes",
            ],
            result=(
                f"FAIL (Reject): UAN_ThreeFactor_STDP failed the Acc_T2>=0.70 acquisition gate in both partial_conflict "
                f"(T2={fmt_ms(c7p_stdp['acc_t2'])}, Joint={fmt_ms(c7p_stdp['joint_score'])} vs ParamMatched {fmt_ms(c7p_pm['joint_score'])}) "
                f"and full_reversal (T2={fmt_ms(c7f_stdp['acc_t2'])}, Joint={fmt_ms(c7f_stdp['joint_score'])} vs ParamMatched {fmt_ms(c7f_pm['joint_score'])}). "
                f"Zero measured forgetting ({fmt_ms(c7f_stdp['forgetting'])}) reflects plasticity-rigidity deadlock, not continual learning."
            ),
            decision=cap7["decision"],
            artifact_checksums={
                "docs/validation/V0_7_0_CAP7.json": h_c7,
                "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md": h_proto,
            },
        ),
        LedgerRecord(
            experiment_id="v070_runtime_batched_cpu_vs_cuda",
            architecture_version="v0.7.0",
            mechanisms_enabled=["K2_batched_CPU_reference", "K2_naive_step_CUDA", "Conv_GRU_same_device_reference"],
            baseline="Same-device Conv_GRU_batched_float32 (CPU-vs-CPU and GPU-vs-GPU)",
            dataset_and_version="synthetic_runtime_workload_B256_S100_v0.7.0",
            train_validation_test_split="N/A (25,600 neuron-steps: B=256, steps=100)",
            random_seed=0,
            hardware=hw_rt,
            parameters=rt["workload"],
            training_budget={"batch_size": 256, "steps": 100},
            accuracy={
                "cpu_K2_f64_nsteps_s": round(rt["cpu"]["UAN_K2_batched_float64"]["neuron_steps_per_s"], 1),
                "cpu_K2_f32_nsteps_s": round(rt["cpu"]["UAN_K2_batched_float32"]["neuron_steps_per_s"], 1),
                "cuda_K2_f64_nsteps_s": round(rt["cuda"]["UAN_K2_batched_float64"]["neuron_steps_per_s"], 1),
                "cuda_K2_f32_nsteps_s": round(rt["cuda"]["UAN_K2_batched_float32"]["neuron_steps_per_s"], 1),
            },
            learning_rate=0.0,
            memory={
                "cpu_K2_f64_rss_mb": round(rt["cpu"]["UAN_K2_batched_float64"]["rss_mb"], 2),
                "cuda_K2_f64_vram_mb": round(rt["cuda"]["UAN_K2_batched_float64"]["peak_vram_mb"], 3),
                "cuda_GRU_f32_vram_mb": round(rt["cuda"]["Conv_GRU_batched_float32"]["peak_vram_mb"], 3),
            },
            compute={
                "cpu_K2_f64_wall_s": round(rt["cpu"]["UAN_K2_batched_float64"]["wall_s"], 4),
                "cpu_GRU_f32_wall_s": round(rt["cpu"]["Conv_GRU_batched_float32"]["wall_s"], 5),
                "cuda_K2_f64_wall_s": round(rt["cuda"]["UAN_K2_batched_float64"]["wall_s"], 4),
                "cuda_GRU_f32_wall_s": round(rt["cuda"]["Conv_GRU_batched_float32"]["wall_s"], 6),
            },
            training_time=round(rt["cpu"]["UAN_K2_batched_float64"]["wall_s"] + rt["cuda"]["UAN_K2_batched_float64"]["wall_s"], 4),
            energy={
                "cpu_energy_j": "unmeasured_never_compared_to_gpu",
                "cuda_K2_f64_j": round(rt["cuda"]["UAN_K2_batched_float64"]["gpu_energy_j"], 3),
                "cuda_K2_f32_j": round(rt["cuda"]["UAN_K2_batched_float32"]["gpu_energy_j"], 3),
                "cuda_GRU_f32_j": round(rt["cuda"]["Conv_GRU_batched_float32"]["gpu_energy_j"], 5),
            },
            failure_conditions=["naive_step_cuda_4.9x_slower_than_batched_cpu_f64", "K2_cuda_uses_645x_more_gpu_energy_than_Conv_GRU_f32"],
            result=(
                f"Batched CPU (4 threads, B=256) reached {rt['cpu']['UAN_K2_batched_float64']['neuron_steps_per_s']:,.0f} "
                f"neuron-steps/s (f64) and {rt['cpu']['UAN_K2_batched_float32']['neuron_steps_per_s']:,.0f} (f32), "
                f"4.9x and 4.0x faster than naive per-step CUDA ({rt['cuda']['UAN_K2_batched_float64']['neuron_steps_per_s']:,.0f} f64, "
                f"{rt['cuda']['UAN_K2_batched_float32']['neuron_steps_per_s']:,.0f} f32). Same-device GPU energy: "
                f"UAN_K2 {rt['cuda']['UAN_K2_batched_float64']['gpu_energy_j']:.2f} J (f64) / "
                f"{rt['cuda']['UAN_K2_batched_float32']['gpu_energy_j']:.2f} J (f32) vs Conv_GRU "
                f"{rt['cuda']['Conv_GRU_batched_float32']['gpu_energy_j']:.4f} J (f32)."
            ),
            decision="Retain",
            artifact_checksums={
                "docs/validation/V0_7_0_CAPS_1_2_4_RT.json": h_124,
                "docs/validation/V0_7_0_PREFLIGHT_SNAPSHOT.json": h_pre,
            },
        ),
    ]

    appended = 0
    for rec in new_records:
        if rec.experiment_id not in existing_ids:
            append_ledger_record(rec, LEDGER_PATH)
            appended += 1

    verify_immutability(preflight)
    render_ledger_markdown(LEDGER_PATH, LEDGER_MD_PATH)
    total_records = len(load_ledger(LEDGER_PATH))
    print(f"Ledger updated: appended={appended}, total_records={total_records}")

    cpu_f64 = rt["cpu"]["UAN_K2_batched_float64"]
    cpu_f32 = rt["cpu"]["UAN_K2_batched_float32"]
    cpu_gru = rt["cpu"]["Conv_GRU_batched_float32"]
    gpu_f64 = rt["cuda"]["UAN_K2_batched_float64"]
    gpu_f32 = rt["cuda"]["UAN_K2_batched_float32"]
    gpu_gru = rt["cuda"]["Conv_GRU_batched_float32"]
    chk = preflight["immutable_artifact_checksums_sha256"]
    c7p_mlp = cap7["regimes"]["partial_conflict"]["conditions"]["Conv_MLP_130p"]
    c7f_mlp = cap7["regimes"]["full_reversal"]["conditions"]["Conv_MLP_130p"]

    bt = chr(96)
    md_lines: List[str] = [
        "# v0.7.0 Seven-Capability Benchmark Campaign Report",
        "",
        f"**Release:** {bt}v0.7.0{bt}  ",
        f"**Protocol:** {bt}docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md{bt} (FROZEN in {bt}v0.6.1{bt}, SHA-256 {bt}{chk['docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md']}{bt}, zero protocol amendments)  ",
        f"**Pre-Campaign Erratum & Snapshot Commit:** {bt}defa4730ba47cb79ad3667f166492c9e274b55e8{bt}  ",
        f"**Preserved {bt}v0.6.1{bt} Tag Commit:** {bt}2ce8ffbe0082070e8df5472c11caf70452f44891{bt} (untouched)  ",
        f"**Multi-Seed Plan:** 10 deterministic seeds {bt}[101..110]{bt} per capability  ",
        f"**Campaign Outcome Tally:** **2 {bt}Retain{bt}** (Capabilities 1, 2) | **2 {bt}Refine{bt}** (Capabilities 5, 6) | **3 {bt}Reject{bt}** (Capabilities 3, 4, 7)",
        "",
        "> **Scientific Scope & Non-Claim Notice:** These controlled synthetic benchmarks quantify where specific biological mechanisms in Unified Neuron-Synapse Architecture earn their computational overhead and where they currently fail. **No general claim of biological equivalence, superior AI performance over conventional models, or solved continual learning is authorized by these results.**",
        "",
        "---",
        "",
        "## 1. Pre-Campaign B3 Seed-Provenance Reconciliation",
        "",
        f"Before executing any {bt}v0.7.0{bt} benchmark, the {bt}v0.6.1{bt} Gate B prose inconsistency was reconciled in [{bt}docs/validation/ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md{bt}](ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md) (commit {bt}defa4730ba47cb79ad3667f166492c9e274b55e8{bt}) without altering {bt}v0.6.1{bt}:",
        "",
        f"- Line 35 of {bt}GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.md{bt} listed {bt}101, 202, 303{bt} among the 7 failed seeds of {bt}[101..110]{bt}. Seeds {bt}202{bt} and {bt}303{bt} belong exclusively to the historical 3-seed set {bt}[101, 202, 303]{bt}; only seed {bt}101{bt} is shared.",
        f"- In the expanded 10-seed set {bt}[101..110]{bt}, the **3 learned seeds** were {bt}104, 105, 110{bt} and the **7 failed seeds** (at {bt}0.500{bt}) were **{bt}101, 102, 103, 106, 107, 108, 109{bt}**.",
        f"- All summary statistics in {bt}GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json{bt} were verified exact over their labeled subsets; no seed results were inferred or altered.",
        f"- Fresh held-out denotes newly generated trial instances from disjoint RNG stream {bt}seed + 10000{bt} with shifted onset {bt}U[-1.5, +2.0] ms{bt} evaluated on the same trained model per seed ID.",
        "",
        "---",
        "",
        "## 2. Preflight Snapshot & Immutable Artifact Checksums",
        "",
        f"Recorded in {bt}docs/validation/V0_7_0_PREFLIGHT_SNAPSHOT.json{bt} prior to campaign execution and verified unchanged after completion:",
        "",
        "| Immutable Artifact | SHA-256 |",
        "|---|---|",
        f"| {bt}docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md{bt} | {bt}{chk['docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md']}{bt} |",
        f"| {bt}manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl{bt} (first 19 {bt}v0.6.0{bt} lines) | {bt}{chk['manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl_first_19_lines']}{bt} |",
        f"| {bt}manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl{bt} (first 27 {bt}v0.6.0{bt}+{bt}v0.6.1{bt} lines) | {bt}{chk['manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl_first_27_lines']}{bt} |",
        f"| {bt}configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json{bt} | {bt}{chk['configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json']}{bt} |",
        f"| {bt}manifests/RELEASE_v0.6.1_SHA256.json{bt} | {bt}{chk['manifests/RELEASE_v0.6.1_SHA256.json']}{bt} |",
        "",
        "---",
        "",
        f"## 3. Master Seven-Capability Summary Table (10 Seeds {bt}[101..110]{bt})",
        "",
        "| # | Capability | Best UAN Variant (Params / Edges) | UAN Primary Metric (Mean +/- SD) | Param-Matched Baseline (Mean +/- SD) | Conventional Reference (Mean +/- SD) | Preregistered Threshold | Pass? | Decision |",
        "|---:|---|---|---|---|---|---|---:|---|",
        f"| **1** | **Signal Integration** | {bt}K2_v061_Calibrated{bt} (2 tr / 10 tot / 4 e) | {bt}{fmt_ms(c1_k2['test_acc'])}{bt} (margin {bt}{fmt_ms(c1_k2['branch_selectivity_margin_mv'])} mV{bt}) | {bt}ParamMatched_MLP_16p{bt} (16p): {bt}{fmt_ms(c1_pm['test_acc'])}{bt} | {bt}Conv_MLP_128p{bt} (128p): {bt}{fmt_ms(c1_cv['test_acc'])}{bt}; {bt}P0_AdEx{bt}: {bt}{fmt_ms(c1_p0['test_acc'])}{bt} | K2 >= 0.85 AND K2 - P0 >= +0.15 | **PASS** | **{bt}Retain{bt}** |",
        f"| **2** | **Selective Processing** | {bt}UAN_VIP_SST_Pyr_Modulated{bt} (0 tr / 10 tot / 10 e) | {bt}{fmt_ms(c2_mod['test_acc'])}{bt} (SNR +{bt}{fmt_ms(c2_mod['snr_gain_db'])} dB{bt}) | {bt}ParamMatched_GatedLinear_10p{bt} (10p): {bt}{fmt_ms(c2_pm['test_acc'])}{bt} | {bt}Conv_GRU_248p{bt} (248p): {bt}{fmt_ms(c2_cv['test_acc'])}{bt}; {bt}UAN_No_Mod{bt}: {bt}{fmt_ms(c2_no['test_acc'])}{bt} | Acc >= 0.85 AND >= +0.10 over unmodulated | **PASS** | **{bt}Retain{bt}** |",
        f"| **3** | **Temporal Learning** | {bt}UAN_ThreeFactor_STDP{bt} (8 tr / 8 tot / 8 e) | {bt}{fmt_ms(c3_stdp['test_acc'])}{bt} ID / {bt}{fmt_ms(c3_stdp['shifted_ood_acc'])}{bt} OOD ({c3_stdp['seeds_gt_075_id']}/10 > 0.75) | {bt}ParamMatched_Linear_8p{bt} (8p): {bt}{fmt_ms(c3_pm['test_acc'])}{bt} ID / {bt}{fmt_ms(c3_pm['shifted_ood_acc'])}{bt} OOD | {bt}Conv_GRU_194p{bt} (194p): {bt}{fmt_ms(c3_cv['test_acc'])}{bt} | Mean >= 0.85 AND >= 8/10 seeds > 0.75 | **FAIL** | **{bt}Reject{bt}** |",
        f"| **4** | **Adaptation** | {bt}UAN_STP_AdEx{bt} (0 tr / 8 tot / 2 e) | {bt}{fmt_ms(c4_stp['post_shift_acc'])}{bt} post-shift (delta {cap4['delta_over_best_null']:+.3f}) | {bt}ParamMatched_MLP_7p{bt} (7p): {bt}{fmt_ms(c4_pm['post_shift_acc'])}{bt} | {bt}Conv_GRU_194p{bt} (194p): {bt}{fmt_ms(c4_cv['post_shift_acc'])}{bt}; {bt}UAN_Fixed{bt}: {bt}{fmt_ms(c4_fix['post_shift_acc'])}{bt}; {bt}P0_LIF{bt}: {bt}{fmt_ms(c4_lif['post_shift_acc'])}{bt} | Post-shift >= 0.80 AND >= +0.10 over P0_LIF/UAN_Fixed | **FAIL** | **{bt}Reject{bt}** |",
        f"| **5** | **Associative Learning** | {bt}UAN_ThreeFactor_STDP{bt} (8 tr / 8 tot / 8 e) | 50ms: {bt}{fmt_ms(c5_stdp['acc_50ms'])}{bt}; 100ms: {bt}{fmt_ms(c5_stdp['acc_100ms'])}{bt} | {bt}ParamMatched_Linear_8p{bt} (8p): 50ms {bt}{fmt_ms(c5_pm['acc_50ms'])}{bt}; 100ms {bt}{fmt_ms(c5_pm['acc_100ms'])}{bt} | {bt}Conv_GRU_230p{bt} (230p): 50ms {bt}{fmt_ms(c5_cv['acc_50ms'])}{bt}; 100ms {bt}{fmt_ms(c5_cv['acc_100ms'])}{bt} | >= 0.85 @ 50 ms AND >= 0.75 @ 100 ms | **FAIL** | **{bt}Refine{bt}** |",
        f"| **6** | **Generalization** | {bt}UAN_ThreeFactor_STDP{bt} (8 tr / 8 tot / 8 e) | OOD {bt}{fmt_ms(c6_stdp['mean_ood_acc'])}{bt}; gap {bt}{fmt_ms(c6_stdp['degradation_gap'])}{bt} | {bt}ParamMatched_Linear_8p{bt} (8p): OOD {bt}{fmt_ms(c6_pm['mean_ood_acc'])}{bt}; gap {bt}{fmt_ms(c6_pm['degradation_gap'])}{bt} | {bt}Conv_MLP_130p{bt} (128p actual): OOD {bt}{fmt_ms(c6_mlp['mean_ood_acc'])}{bt}; {bt}Conv_GRU_230p{bt}: {bt}{fmt_ms(c6_gru['mean_ood_acc'])}{bt} | OOD >= 0.80 AND gap <= param-matched | **FAIL** | **{bt}Refine{bt}** |",
        f"| **7** | **Stability** | {bt}UAN_ThreeFactor_STDP{bt} (8 tr / 8 tot / 8 e) | Partial: T2 {bt}{fmt_ms(c7p_stdp['acc_t2'])}{bt}, Joint {bt}{fmt_ms(c7p_stdp['joint_score'])}{bt}; Full: T2 {bt}{fmt_ms(c7f_stdp['acc_t2'])}{bt}, Joint {bt}{fmt_ms(c7f_stdp['joint_score'])}{bt} | {bt}ParamMatched_Linear_8p{bt} (8p): Partial Joint {bt}{fmt_ms(c7p_pm['joint_score'])}{bt}; Full Joint {bt}{fmt_ms(c7f_pm['joint_score'])}{bt} | {bt}Conv_MLP_130p{bt} (128p actual): Partial Joint {bt}{fmt_ms(c7p_mlp['joint_score'])}{bt}; Full Joint {bt}{fmt_ms(c7f_mlp['joint_score'])}{bt} | Acc_T2 >= 0.70 AND Joint > param-matched | **FAIL** | **{bt}Reject{bt}** |",
        "",
        "---",
        "",
        "## 4. Detailed Capability Results & Failure Tracking",
        "",
        f"### Capability 1 -- Signal Integration (**PASS -> {bt}Retain{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAPS_1_2_4_RT.json{bt} ({bt}1_signal_integration{bt})",
        f"- **Split:** 80 train / 40 val / 80 test across seeds {bt}[101..110]{bt}.",
        f"- **Separation of claims:** This synthetic spatial-integration result demonstrates compartmental branch selectivity (+{fmt_ms(c1_k2['branch_selectivity_margin_mv'])} mV margin, delta +{cap1['delta_k2_minus_p0']:.3f} over {bt}P0_AdEx{bt}). It is reported **separately** from human somatic current-clamp biological correspondence and composite CV performance, where {bt}P0_AdEx{bt} remains the somatic current-clamp reference (cv_loss 12.292 vs K2_v061 12.381) and the 12 previously observed donors remain labeled {bt}previously_observed_diagnostic{bt}.",
        "",
        "| Condition | Trainable | Total | Edges | Test Acc (Mean +/- SD) | Min - Max | Extra Metric | 10-Seed Wall | Device |",
        "|---|---:|---:|---:|---:|---|---|---:|---|",
        f"| {bt}K2_v061_Calibrated{bt} | {c1_k2['trainable_params']} | {c1_k2['total_params']} | {c1_k2['directed_edges']} | {bt}{fmt_ms(c1_k2['test_acc'])}{bt} | {bt}{c1_k2['test_acc']['min']:.3f} - {c1_k2['test_acc']['max']:.3f}{bt} | margin {bt}{fmt_ms(c1_k2['branch_selectivity_margin_mv'])} mV{bt} | {c1_k2['total_wall_s_10seeds']:.2f} s | {c1_k2['device']} |",
        f"| {bt}P0_AdEx{bt} | {c1_p0['trainable_params']} | {c1_p0['total_params']} | {c1_p0['directed_edges']} | {bt}{fmt_ms(c1_p0['test_acc'])}{bt} | {bt}{c1_p0['test_acc']['min']:.3f} - {c1_p0['test_acc']['max']:.3f}{bt} | margin {bt}{fmt_ms(c1_p0['branch_selectivity_margin_mv'])} mV{bt} | {c1_p0['total_wall_s_10seeds']:.2f} s | {c1_p0['device']} |",
        f"| {bt}ParamMatched_MLP_16p{bt} | {c1_pm['trainable_params']} | {c1_pm['total_params']} | {c1_pm['directed_edges']} | {bt}{fmt_ms(c1_pm['test_acc'])}{bt} | {bt}{c1_pm['test_acc']['min']:.3f} - {c1_pm['test_acc']['max']:.3f}{bt} | -- | {c1_pm['total_wall_s_10seeds']:.2f} s | {c1_pm['device']} |",
        f"| {bt}Conv_MLP_128p{bt} | {c1_cv['trainable_params']} | {c1_cv['total_params']} | {c1_cv['directed_edges']} | {bt}{fmt_ms(c1_cv['test_acc'])}{bt} | {bt}{c1_cv['test_acc']['min']:.3f} - {c1_cv['test_acc']['max']:.3f}{bt} | -- | {c1_cv['total_wall_s_10seeds']:.2f} s | {c1_cv['device']} |",
        "",
        f"### Capability 2 -- Selective Processing (**PASS -> {bt}Retain{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAPS_1_2_4_RT.json{bt} ({bt}2_selective_processing{bt})",
        f"- **Split:** 60 train / 30 val / 60 test across seeds {bt}[101..110]{bt}.",
        f"- **Finding:** Context-gated {bt}OP-4a{bt} / VIP->SST->Pyr disinhibition ({bt}UAN_VIP_SST_Pyr_Modulated{bt}) cleared both preregistered gates ({c2_mod['test_acc']['mean']:.3f} >= 0.85 and delta +{cap2['delta_mod_minus_nomod']:.3f} >= +0.10 over {bt}UAN_No_Modulation{bt}), delivering +{fmt_ms(c2_mod['snr_gain_db'])} dB SNR gain. {bt}ParamMatched_GatedLinear_10p{bt} reached {fmt_ms(c2_pm['test_acc'])}; no AI-superiority claim is made.",
        "",
        "| Condition | Trainable | Total | Edges | Test Acc (Mean +/- SD) | Min - Max | SNR Gain (dB) | 10-Seed Wall | Device |",
        "|---|---:|---:|---:|---:|---|---|---:|---|",
        f"| {bt}UAN_VIP_SST_Pyr_Modulated{bt} | {c2_mod['trainable_params']} | {c2_mod['total_params']} | {c2_mod['directed_edges']} | {bt}{fmt_ms(c2_mod['test_acc'])}{bt} | {bt}{c2_mod['test_acc']['min']:.3f} - {c2_mod['test_acc']['max']:.3f}{bt} | {bt}{fmt_ms(c2_mod['snr_gain_db'])}{bt} | {c2_mod['total_wall_s_10seeds']:.2f} s | {c2_mod['device']} |",
        f"| {bt}UAN_No_Modulation{bt} | {c2_no['trainable_params']} | {c2_no['total_params']} | {c2_no['directed_edges']} | {bt}{fmt_ms(c2_no['test_acc'])}{bt} | {bt}{c2_no['test_acc']['min']:.3f} - {c2_no['test_acc']['max']:.3f}{bt} | {bt}{fmt_ms(c2_no['snr_gain_db'])}{bt} | {c2_no['total_wall_s_10seeds']:.2f} s | {c2_no['device']} |",
        f"| {bt}ParamMatched_GatedLinear_10p{bt} | {c2_pm['trainable_params']} | {c2_pm['total_params']} | {c2_pm['directed_edges']} | {bt}{fmt_ms(c2_pm['test_acc'])}{bt} | {bt}{c2_pm['test_acc']['min']:.3f} - {c2_pm['test_acc']['max']:.3f}{bt} | -- | {c2_pm['total_wall_s_10seeds']:.2f} s | {c2_pm['device']} |",
        f"| {bt}Conv_GRU_248p{bt} | {c2_cv['trainable_params']} | {c2_cv['total_params']} | {c2_cv['directed_edges']} | {bt}{fmt_ms(c2_cv['test_acc'])}{bt} | {bt}{c2_cv['test_acc']['min']:.3f} - {c2_cv['test_acc']['max']:.3f}{bt} | -- | {c2_cv['total_wall_s_10seeds']:.2f} s | {c2_cv['device']} |",
        "",
        f"### Capability 3 -- Temporal Learning (**FAIL -> {bt}Reject{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAP3.json{bt}",
        f"- **Split:** 80 train / 40 val / 80 ID test / 80 shifted-onset OOD test across seeds {bt}[101..110]{bt}.",
        f"- **Tracked failure:** Although delayed-arrival STDP timing is unit-tested, **silent-output deadlock persisted on 9/10 seeds** for {bt}UAN_ThreeFactor_STDP{bt} (only {c3_stdp['seeds_gt_075_id']}/10 seeds > 0.75, mean {fmt_ms(c3_stdp['test_acc'])}). Adding threshold homeostasis ({bt}UAN_ThreeFactor_STDP_Homeostatic{bt}, {fmt_ms(c3_hom['test_acc'])} ID / {fmt_ms(c3_hom['shifted_ood_acc'])} OOD, {c3_hom['seeds_gt_075_id']}/10 seeds > 0.75) did not clear the frozen threshold. {bt}ParamMatched_Linear_8p{bt} achieved {fmt_ms(c3_pm['test_acc'])} ID and {fmt_ms(c3_pm['shifted_ood_acc'])} OOD.",
        "",
        "| Condition | Trainable | Total | Edges | ID Test Acc | Shifted-OOD Acc | Seeds > 0.75 (ID/OOD) | 10-Seed Wall | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cname, cv in cap3["conditions"].items():
        md_lines.append(
            f"| {bt}{cname}{bt} | {cv['trainable_params']} | {cv['total_params']} | {cv['directed_edges']} | "
            f"{bt}{fmt_ms(cv['test_acc'])}{bt} | {bt}{fmt_ms(cv['shifted_ood_acc'])}{bt} | {cv['seeds_gt_075_id']}/10 / {cv['seeds_gt_075_ood']}/10 | "
            f"{cv['total_wall_s_10seeds']:.2f} s | {cv['device']} |"
        )

    md_lines.extend([
        "",
        f"### Capability 4 -- Adaptation (**FAIL -> {bt}Reject{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAPS_1_2_4_RT.json{bt} ({bt}4_adaptation{bt})",
        f"- **Split:** 60 train / 40 pre-shift test / 40 post-shift test across seeds {bt}[101..110]{bt}.",
        f"- **Tracked failure:** Under the 3x firing-rate step shift, {bt}UAN_STP_AdEx{bt} collapsed to {fmt_ms(c4_stp['post_shift_acc'])} in both pre-shift and post-shift regimes due to synaptic over-depression and AdEx adaptation, whereas unadapted {bt}UAN_Fixed{bt} ({fmt_ms(c4_fix['post_shift_acc'])}) and {bt}P0_LIF{bt} ({fmt_ms(c4_lif['post_shift_acc'])}) solved the task cleanly (delta {cap4['delta_over_best_null']:+.3f}).",
        "",
        "| Condition | Trainable | Total | Edges | Pre-Shift Acc | Post-Shift Acc | Adapt Time (ms) | 10-Seed Wall | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for cname, cv in cap4["conditions"].items():
        at = f"{bt}{fmt_ms(cv['adaptation_time_ms'], 2)}{bt}" if "adaptation_time_ms" in cv else "--"
        md_lines.append(
            f"| {bt}{cname}{bt} | {cv['trainable_params']} | {cv['total_params']} | {cv['directed_edges']} | "
            f"{bt}{fmt_ms(cv['pre_shift_acc'])}{bt} | {bt}{fmt_ms(cv['post_shift_acc'])}{bt} | {at} | "
            f"{cv['total_wall_s_10seeds']:.2f} s | {cv['device']} |"
        )

    md_lines.extend([
        "",
        f"### Capability 5 -- Associative Learning (**FAIL -> {bt}Refine{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAP5.json{bt}",
        f"- **Split:** 60 train / 30 val / 60 test per silent gap (25, 50, 100 ms) across seeds {bt}[101..110]{bt}.",
        f"- **Finding:** {bt}UAN_ThreeFactor_STDP{bt} demonstrated genuine delayed credit assignment across all three silent gaps ({fmt_ms(c5_stdp['acc_25ms'])} @ 25ms, {fmt_ms(c5_stdp['acc_50ms'])} @ 50ms, {fmt_ms(c5_stdp['acc_100ms'])} @ 100ms), well above {bt}UAN_Fixed{bt} and {bt}UAN_STP_Only{bt}, but high across-seed variance kept both means below the preregistered >= 0.85 @ 50 ms and >= 0.75 @ 100 ms gates.",
        "",
        "| Condition | Trainable | Total | Edges | Acc @ 25 ms | Acc @ 50 ms | Acc @ 100 ms | 10-Seed Wall | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for cname, cv in cap5["conditions"].items():
        md_lines.append(
            f"| {bt}{cname}{bt} | {cv['trainable_params']} | {cv['total_params']} | {cv['directed_edges']} | "
            f"{bt}{fmt_ms(cv['acc_25ms'])}{bt} | {bt}{fmt_ms(cv['acc_50ms'])}{bt} | {bt}{fmt_ms(cv['acc_100ms'])}{bt} | "
            f"{cv['total_wall_s_10seeds']:.2f} s | {cv['device']} |"
        )

    md_lines.extend([
        "",
        f"### Capability 6 -- Generalization (**FAIL -> {bt}Refine{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAP6.json{bt}",
        f"- **Split:** 80 clean train / 40 clean val / 60 ID test / 3 x 60 OOD test (4 ms jitter, 30% spike dropout, 1.5x rate scaling) across seeds {bt}[101..110]{bt}.",
        f"- **Finding:** {bt}UAN_ThreeFactor_STDP{bt} achieved {fmt_ms(c6_stdp['mean_ood_acc'])} mean OOD (gap {fmt_ms(c6_stdp['degradation_gap'])}) and {bt}UAN_Full_Compartmental{bt} achieved {fmt_ms(c6_full['mean_ood_acc'])} OOD (gap {fmt_ms(c6_full['degradation_gap'])}), below the >= 0.80 OOD gate and slightly exceeding {bt}ParamMatched_Linear_8p{bt} degradation ({fmt_ms(c6_pm['degradation_gap'])}). Note: {bt}Conv_MLP_130p{bt} has exactly 128 trainable/total parameters.",
        "",
        "| Condition | Trainable | Total | Edges | ID Acc | Mean OOD Acc | Degradation Gap | Jitter / Dropout / Rate-Scale | 10-Seed Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for cname, cv in cap6["conditions"].items():
        md_lines.append(
            f"| {bt}{cname}{bt} | {cv['trainable_params']} | {cv['total_params']} | {cv['directed_edges']} | "
            f"{bt}{fmt_ms(cv['id_acc'])}{bt} | {bt}{fmt_ms(cv['mean_ood_acc'])}{bt} | {bt}{fmt_ms(cv['degradation_gap'])}{bt} | "
            f"{bt}{cv['ood_jitter_4ms']['mean']:.3f}{bt} / {bt}{cv['ood_dropout_30pct']['mean']:.3f}{bt} / {bt}{cv['ood_rate_scale_1_5x']['mean']:.3f}{bt} | "
            f"{cv['total_wall_s_10seeds']:.2f} s |"
        )

    md_lines.extend([
        "",
        f"### Capability 7 -- Stability (**FAIL -> {bt}Reject{bt}**)",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAP7.json{bt}",
        f"- **Split:** Task 1 (60 train / 40 test) -> Task 2 (60 train / 40 test), zero replay, across seeds {bt}[101..110]{bt} in {bt}partial_conflict{bt} and {bt}full_reversal{bt} regimes.",
        f"- **Tracked failure (rigidity vs. retention):** {bt}UAN_ThreeFactor_STDP{bt} recorded {bt}Forgetting = 0.000 +/- 0.000{bt} in both regimes **strictly because it failed to acquire Task 2** ({bt}Acc_T2 = {fmt_ms(c7p_stdp['acc_t2'])}{bt} partial, {bt}{fmt_ms(c7f_stdp['acc_t2'])}{bt} full reversal, failing the preregistered {bt}Acc_T2 >= 0.70{bt} acquisition gate). Joint score ({fmt_ms(c7p_stdp['joint_score'])} partial / {fmt_ms(c7f_stdp['joint_score'])} full) trailed {bt}ParamMatched_Linear_8p{bt} ({fmt_ms(c7p_pm['joint_score'])} / {fmt_ms(c7f_pm['joint_score'])}). Zero forgetting under failed Task 2 acquisition is **plasticity-rigidity deadlock**, not continual learning.",
        "",
        "#### 7A. Partial Conflict Regime",
        f"| Condition | Trainable | Total | Edges | {bt}Acc_T1_before{bt} | {bt}Acc_T2{bt} | {bt}Acc_T1_after{bt} | {bt}Forgetting{bt} | {bt}Joint Score{bt} | 10-Seed Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cname, cv in cap7["regimes"]["partial_conflict"]["conditions"].items():
        md_lines.append(
            f"| {bt}{cname}{bt} | {cv['trainable_params']} | {cv['total_params']} | {cv['directed_edges']} | "
            f"{bt}{fmt_ms(cv['acc_t1_before'])}{bt} | {bt}{fmt_ms(cv['acc_t2'])}{bt} | {bt}{fmt_ms(cv['acc_t1_after'])}{bt} | "
            f"{bt}{fmt_ms(cv['forgetting'])}{bt} | {bt}{fmt_ms(cv['joint_score'])}{bt} | {cv['total_wall_s_10seeds']:.2f} s |"
        )

    md_lines.extend([
        "",
        "#### 7B. Full Reversal Regime",
        f"| Condition | Trainable | Total | Edges | {bt}Acc_T1_before{bt} | {bt}Acc_T2{bt} | {bt}Acc_T1_after{bt} | {bt}Forgetting{bt} | {bt}Joint Score{bt} | 10-Seed Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cname, cv in cap7["regimes"]["full_reversal"]["conditions"].items():
        md_lines.append(
            f"| {bt}{cname}{bt} | {cv['trainable_params']} | {cv['total_params']} | {cv['directed_edges']} | "
            f"{bt}{fmt_ms(cv['acc_t1_before'])}{bt} | {bt}{fmt_ms(cv['acc_t2'])}{bt} | {bt}{fmt_ms(cv['acc_t1_after'])}{bt} | "
            f"{bt}{fmt_ms(cv['forgetting'])}{bt} | {bt}{fmt_ms(cv['joint_score'])}{bt} | {cv['total_wall_s_10seeds']:.2f} s |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 5. Same-Device Runtime, Memory, and Energy Boundaries",
        "",
        f"- **Raw artifact:** {bt}docs/validation/V0_7_0_CAPS_1_2_4_RT.json{bt} ({bt}runtime_benchmark{bt})",
        "- **Workload:** B = 256 parallel trials x 100 simulation steps (25,600 neuron-steps).",
        "- **Energy boundary policy:** CPU energy is unmeasured (null) and is **never** compared against GPU board power (nvidia-smi). GPU energy is compared strictly GPU-vs-GPU on the same NVIDIA GeForce RTX 5070.",
        "",
        "| Device & Model | Wall Time (s) | Throughput | Memory | GPU Power (W) | GPU Energy (J) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **CPU (4 thr)** {bt}UAN_K2_batched_float64{bt} | {bt}{cpu_f64['wall_s']:.4f}{bt} | {bt}{cpu_f64['neuron_steps_per_s']:,.1f}{bt} neuron-steps/s | {bt}{cpu_f64['rss_mb']:.1f}{bt} MB RSS | unmeasured | unmeasured |",
        f"| **CPU (4 thr)** {bt}UAN_K2_batched_float32{bt} | {bt}{cpu_f32['wall_s']:.4f}{bt} | {bt}{cpu_f32['neuron_steps_per_s']:,.1f}{bt} neuron-steps/s | {bt}{cpu_f32['rss_mb']:.1f}{bt} MB RSS | unmeasured | unmeasured |",
        f"| **CPU (4 thr)** {bt}Conv_GRU_batched_float32{bt} | {bt}{cpu_gru['wall_s']:.5f}{bt} | {bt}{cpu_gru['trials_per_s']:,.1f}{bt} trials/s | -- | unmeasured | unmeasured |",
        f"| **CUDA (RTX 5070)** {bt}UAN_K2_batched_float64{bt} | {bt}{gpu_f64['wall_s']:.4f}{bt} | {bt}{gpu_f64['neuron_steps_per_s']:,.1f}{bt} neuron-steps/s | {bt}{gpu_f64['peak_vram_mb']:.2f}{bt} MB VRAM | {bt}{gpu_f64['gpu_power_w']:.2f}{bt} | {bt}{gpu_f64['gpu_energy_j']:.3f}{bt} |",
        f"| **CUDA (RTX 5070)** {bt}UAN_K2_batched_float32{bt} | {bt}{gpu_f32['wall_s']:.4f}{bt} | {bt}{gpu_f32['neuron_steps_per_s']:,.1f}{bt} neuron-steps/s | {bt}{gpu_f32['peak_vram_mb']:.2f}{bt} MB VRAM | {bt}{gpu_f32['gpu_power_w']:.2f}{bt} | {bt}{gpu_f32['gpu_energy_j']:.3f}{bt} |",
        f"| **CUDA (RTX 5070)** {bt}Conv_GRU_batched_float32{bt} | {bt}{gpu_gru['wall_s']:.6f}{bt} | {bt}{gpu_gru['trials_per_s']:,.1f}{bt} trials/s | {bt}{gpu_gru['peak_vram_mb']:.2f}{bt} MB VRAM | {bt}{gpu_gru['gpu_power_w']:.2f}{bt} | {bt}{gpu_gru['gpu_energy_j']:.5f}{bt} |",
        "",
        f"- **Key runtime finding:** Batched CPU (float64) is **4.90x faster** than naive step-by-step CUDA (float64) and **3.96x faster** in float32, confirming batched CPU as the required performance reference until sync-free fused CUDA kernels exist. On the same RTX 5070 GPU, {bt}Conv_GRU_batched_float32{bt} ran 1,116x faster and used 645x less GPU board energy than {bt}UAN_K2_batched_float64{bt} ({gpu_gru['gpu_energy_j']:.4f} J vs {gpu_f64['gpu_energy_j']:.3f} J).",
        "",
        "---",
        "",
        "## 6. Open Limitations & Unresolved Failures",
        "",
        f"1. **Capability 3 (Temporal Learning -- {bt}Reject{bt}):** Silent-output deadlock persisted on 9/10 seeds for {bt}UAN_ThreeFactor_STDP{bt}, and threshold homeostasis (0/10 seeds > 0.75) failed to resolve it.",
        f"2. **Capability 4 (Adaptation -- {bt}Reject{bt}):** {bt}UAN_STP_AdEx{bt} suffered over-depression / adaptation collapse (0.500 post-shift) where unadapted {bt}UAN_Fixed{bt} (0.988) and {bt}P0_LIF{bt} (0.968) succeeded.",
        f"3. **Capability 7 (Stability -- {bt}Reject{bt}):** Plasticity-rigidity deadlock prevented Task 2 acquisition (0.540 partial, 0.250 full reversal) despite 0.000 measured forgetting.",
        f"4. **Capabilities 5 & 6 ({bt}Refine{bt}):** Delayed credit assignment and OOD generalization are functional above chance but trail {bt}ParamMatched_Linear_8p{bt} and miss preregistered thresholds due to high across-seed variance.",
        f"5. **Human Biological Validation (Unchanged from {bt}v0.6.1{bt}):**",
        "   - Raw DANDI:002018 NWB voltage traces remain absent locally (feature-level correspondence only, not waveform-level validation).",
        "   - Specific membrane capacitance (C_m: Eyal et al. 2016 ~0.45 uF/cm^2 vs. Gooch et al. 2022 ~0.9-1.0 uF/cm^2) remains an open discrepancy.",
        f"   - {bt}P0_AdEx{bt} remains the somatic current-clamp reference; the 12 previously observed donors remain {bt}previously_observed_diagnostic{bt}, and a fresh independent human cohort is still required for confirmatory K2 validation.",
        "",
    ])

    REPORT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {REPORT_MD_PATH.relative_to(ROOT)} ({len(md_lines)} lines)")


if __name__ == "__main__":
    main()
