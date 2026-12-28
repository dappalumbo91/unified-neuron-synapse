"""Deterministic audit tests for v0.7.2 Pre-v0.8.0 Validation artifacts and ledger immutability."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from unified_neuron_synapse.validation.ledger import (
    REQUIRED_LEDGER_FIELDS,
    VALID_DECISIONS,
    load_ledger,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_DIR = REPO_ROOT / "docs" / "validation"
ARCH_DIR = REPO_ROOT / "docs" / "architecture"
LEDGER_PATH = REPO_ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
V071_LEDGER_40_SHA256 = "0edbbc23846073b39d000fe6865d9022d833b12dbe5d2adead7c5dd5f11d0d68"
PROTOCOL_SHA256 = "ce75431707d10d1a15f4fd356921630abead10b342a81d05167dc41568b33c9d"
SEEDS_10 = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]

V072_IDS = {
    "v072_wp1_float32_numerical_behavioral_audit": "Refine",
    "v072_wp2_cap3_a5_stdp_regression": "Retain",
    "v072_wp2_cap4_stp_adex_adaptation_regression": "Retain",
    "v072_wp3_cap5_associative_learning_a5_retest": "Retain",
    "v072_wp3_cap6_generalization_a5_retest": "Refine",
    "v072_wp3_cap7_stability_a5_retest": "Refine",
}


def _load(name: str) -> dict:
    return json.loads((VAL_DIR / name).read_text(encoding="utf-8"))


def test_v071_ledger_lines_1_to_40_immutable_and_v072_records_valid() -> None:
    raw_lines = LEDGER_PATH.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= 46
    assert hashlib.sha256(b"".join(raw_lines[:40])).hexdigest() == V071_LEDGER_40_SHA256

    records = load_ledger(LEDGER_PATH)
    v072 = [r for r in records if r["architecture_version"] == "v0.7.2"]
    assert len(v072) == 6
    assert {r["experiment_id"] for r in v072} == set(V072_IDS)
    for r in v072:
        for f in REQUIRED_LEDGER_FIELDS:
            assert f in r and r[f] is not None
        assert "recorded_at_utc" in r and r["recorded_at_utc"]
        assert r["decision"] in VALID_DECISIONS
        assert r["decision"] == V072_IDS[r["experiment_id"]]
        for rel, digest in r["artifact_checksums"].items():
            assert not Path(rel).is_absolute() and "\\" not in rel
            assert hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() == digest


def test_v072_protocol_frozen_hash() -> None:
    digest = hashlib.sha256((VAL_DIR / "V0_7_2_VALIDATION_PROTOCOL.md").read_bytes()).hexdigest()
    assert digest == PROTOCOL_SHA256
    for name in (
        "V0_7_2_WP1_FLOAT32_AUDIT.json",
        "V0_7_2_WP2_REGRESSION_CAP3_CAP4.json",
        "V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json",
    ):
        assert _load(name)["protocol_sha256"] == PROTOCOL_SHA256


def test_v072_wp1_float32_audit() -> None:
    wp1 = _load("V0_7_2_WP1_FLOAT32_AUDIT.json")
    gs = wp1["gate_summary"]
    assert gs["cuda_f64_all_gates_passed"] is True
    assert gs["cpu_f32_all_gates_passed"] is False
    assert gs["cuda_f32_all_gates_passed"] is False
    assert gs["mixed_precision_required"] is True

    p1a = wp1["probe_1a_neuron_adex"]
    for kernel in ("step", "step_fast"):
        assert p1a[kernel]["ref_total_spikes"] == 185
        assert p1a[kernel]["cuda_f64"]["spike_step_mismatches"] == 0
        assert p1a[kernel]["cpu_f32"]["spike_time_max_diff_ms"] > 0.10
        assert p1a[kernel]["cuda_f32"]["spike_time_max_diff_ms"] > 0.10

    p1b = wp1["probe_1b_microcircuit_learning"]
    assert p1b["seeds"] == [201, 202, 203, 204, 205]
    comps = p1b["comparisons"]
    assert comps["cuda_f64"]["all_gates_passed"] is True
    assert comps["cuda_f64"]["failed_gates"] == []
    for mode in ("cpu_f32", "cuda_f32"):
        assert comps[mode]["all_gates_passed"] is False
        assert comps[mode]["failed_gates"] == ["bound_hit_diff"]
        assert comps[mode]["bound_hit_diff_count"] == 179
        assert comps[mode]["bound_hit_diff_rate"] > 0.02
        assert comps[mode]["mean_abs_diff_id"] == 0.0
        assert comps[mode]["mean_abs_diff_ood"] == 0.0
        assert comps[mode]["pass_agreement_rate"] == 1.0

    p1c = wp1["probe_1c_throughput_reconciliation"]
    assert p1c["v071_reference_comparison"]["v071_energy_B256_f32_nsteps_s"] == 63147.17
    assert p1c["runs"]["B256_T100_float32"]["batch50_wall_nsteps_s"] > 400000


def test_v072_wp2_regressions() -> None:
    wp2 = _load("V0_7_2_WP2_REGRESSION_CAP3_CAP4.json")
    assert wp2["seeds"] == SEEDS_10
    for prec in ("float64", "float32"):
        c3 = wp2["cap3_regression"][prec]
        assert c3["passed_regression"] is True
        assert c3["fresh_id_acc"]["mean"] >= 0.85
        assert c3["fresh_ood_acc"]["mean"] >= 0.80
        assert c3["seeds_passed_075"] >= 8
        c4 = wp2["cap4_regression"][prec]
        assert c4["passed_regression"] is True
        ad = c4["conditions"]["UAN_STP_AdEx"]
        assert ad["pre_shift_acc"]["mean"] >= 0.85
        assert ad["steady_state_post_shift_acc"]["mean"] >= 0.80
        assert ad["steady_state_post_shift_acc"]["mean"] - c4["conditions"]["UAN_Fixed"]["steady_state_post_shift_acc"]["mean"] >= 0.15
        assert ad["seeds_recovered_080"] >= 8
    assert wp2["cap3_f32_vs_f64"]["max_abs_diff"] == 0.0
    assert wp2["cap3_f32_vs_f64"]["pass_agreement_count"] == 10
    assert wp2["cap4_f32_vs_f64"]["max_abs_diff_ss"] == 0.0


def test_v072_wp3_cap5_cap6_cap7_retest() -> None:
    wp3 = _load("V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json")
    assert wp3["precision_mode"] == "cpu_float64_verified_reference"

    cap5 = wp3["cap5"]
    a5 = cap5["conditions"]["UAN_ThreeFactor_STDP_A5"]
    assert cap5["passed"] is True and cap5["decision"] == "Retain"
    assert a5["acc_50ms"]["mean"] >= 0.85 and a5["acc_100ms"]["mean"] >= 0.75
    assert a5["seeds_ge_075"] == {"25": 10, "50": 10, "100": 10}

    cap6 = wp3["cap6"]
    best = cap6["conditions"][cap6["best_uan_variant"]]
    assert cap6["best_uan_variant"] == "UAN_Full_Compartmental_A5"
    assert cap6["passed"] is False and cap6["decision"] == "Refine"
    assert best["mean_ood_acc"]["mean"] >= 0.80
    assert best["degradation_gap"]["mean"] > cap6["conditions"]["ParamMatched_Linear_8p"]["degradation_gap"]["mean"]
    for key in ("ood_jitter_4ms", "ood_dropout_30pct", "ood_rate_scale_1_5x"):
        assert key in best

    cap7 = wp3["cap7"]
    assert cap7["passed"] is False and cap7["decision"] == "Refine"
    partial = cap7["regimes"]["partial_conflict"]
    full = cap7["regimes"]["full_reversal"]
    assert partial["passed_regime"] is False
    assert partial["uan_acc_t2_ge_070"] is False
    assert partial["forgetting_interpretable"] is False
    assert partial["conditions"]["UAN_ThreeFactor_STDP_A5"]["acc_t2"]["mean"] < 0.70
    assert full["uan_acc_t2_ge_070"] is True
    assert full["forgetting_interpretable"] is True
    assert full["conditions"]["UAN_ThreeFactor_STDP_A5"]["forgetting"]["mean"] > 0.5
    for regime in (partial, full):
        for cond in regime["conditions"].values():
            for key in ("acc_t1_before", "acc_t2", "acc_t1_after", "forgetting", "joint_score"):
                assert key in cond


def test_v072_wp4_design_and_report_present() -> None:
    design = (ARCH_DIR / "V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md").read_text(encoding="utf-8")
    for token in ("K2", "OP4a/OP4b", "A5", "STP-AdEx", "consolidation", "mixed", "general-purpose"):
        assert token in design
    alias = ARCH_DIR / "V0_8_0_INTEGRATED_LEARNING_DESIGN.md"
    assert alias.read_bytes() == (ARCH_DIR / "V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md").read_bytes()

    report = (VAL_DIR / "V0_7_2_VALIDATION_REPORT.md").read_text(encoding="utf-8")
    for token in (
        "Probe 1A",
        "Probe 1B",
        "Probe 1C",
        "bound_hit_diff",
        "mixed_precision_required",
        "0.0559375",
        "partial_conflict",
        "full_reversal",
        "0edbbc23846073b39d000fe6865d9022d833b12dbe5d2adead7c5dd5f11d0d68",
        "Unresolved Problems",
    ):
        assert token in report
