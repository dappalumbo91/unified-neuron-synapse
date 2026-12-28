"""Deterministic audit tests for v0.7.1 Staged Remediation artifacts and v0.7.0 / ledger immutability."""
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
LEDGER_PATH = REPO_ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
V070_LEDGER_35_SHA256 = "0a32c410c1024c391d829cdc26162e07c2b82e42193ff2a2b04db0bdd29c522d"
SEEDS_10 = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]


def test_v070_ledger_immutability_and_v071_records() -> None:
    raw_lines = LEDGER_PATH.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= 40
    assert hashlib.sha256(b"".join(raw_lines[:35])).hexdigest() == V070_LEDGER_35_SHA256

    records = load_ledger(LEDGER_PATH)
    v071 = [r for r in records if r["architecture_version"] == "v0.7.1"]
    assert len(v071) == 5
    expected_ids = {
        "v071_wp1_cap1_param_matched_audit",
        "v071_wp1_cap2_2x2_factorial_ablation",
        "v071_wp2_cap3_stdp_deadlock_remediation",
        "v071_wp3_cap4_adaptation_remediation",
        "v071_wp4_cuda_profile_schur_cudagraph_energy",
    }
    assert {r["experiment_id"] for r in v071} == expected_ids
    for r in v071:
        for f in REQUIRED_LEDGER_FIELDS:
            assert f in r
        assert "recorded_at_utc" in r
        assert r["decision"] in VALID_DECISIONS


def test_v071_wp1_retained_validation_artifacts() -> None:
    wp1 = json.loads((VAL_DIR / "V0_7_1_WP1_RETAINED_VALIDATION.json").read_text(encoding="utf-8"))
    cap1 = wp1["cap1_signal_integration"]
    assert cap1["split"]["seeds"] == SEEDS_10
    assert cap1["passed"] is True and cap1["decision"] == "Retain"
    assert cap1["conditions"]["ParamMatched_MLP_10p"]["within_pm15_band"] is True
    assert cap1["conditions"]["ParamMatched_MLP_11p"]["within_pm15_band"] is True
    assert cap1["conditions"]["LargerRef_MLP_16p"]["within_pm15_band"] is False
    assert cap1["conditions"]["K2_v061_Calibrated"]["test_acc"]["mean"] == 1.0

    cap2 = wp1["cap2_selective_processing_2x2"]
    assert cap2["split"]["seeds"] == SEEDS_10
    assert len(cap2["cells"]) == 4
    fx = cap2["factorial_effects"]["accuracy"]
    assert fx["main_effect_OP4b_disinhibition"]["mean"] > 0.15
    assert fx["interaction_OP4a_x_OP4b"]["p_value"] < 0.05


def test_v071_wp2_wp3_wp4_artifacts_and_energy_policy() -> None:
    wp2 = json.loads((VAL_DIR / "V0_7_1_WP2_STDP_REMEDIATION.json").read_text(encoding="utf-8"))
    assert wp2["best_ablation"] == "A5_Combined_A1_A3"
    assert wp2["best_passed"] is True
    a5 = wp2["ablations"]["A5_Combined_A1_A3"]
    assert a5["seeds_gt_075_id"] == 10 and a5["seeds_gt_075_ood"] == 10
    assert wp2["ablations"]["A0_v070_Baseline"]["passed_gate"] is False

    wp3 = json.loads((VAL_DIR / "V0_7_1_WP3_ADAPTATION_REMEDIATION.json").read_text(encoding="utf-8"))
    assert wp3["v070_preshift_diagnosis"]["max_spikes_pre"] == 0
    assert wp3["passed"] is True and wp3["decision"] == "Retain"
    assert wp3["conditions"]["UAN_STP_AdEx"]["recovered_seeds_ge_080"] == 10
    assert wp3["conditions"]["UAN_Fixed"]["steady_state_post_shift_acc"]["mean"] == 0.5

    wp4 = json.loads((VAL_DIR / "V0_7_1_WP4_CUDA_PROFILE_ENERGY.json").read_text(encoding="utf-8"))
    for m in wp4["cpu_4thread_comparison"].values():
        assert m["energy_j"] is None
    for m in wp4["numerical_equivalence"].values():
        assert m["spike_mismatches"] == 0
    assert wp4["cuda_profiling_breakdown"]["B256_T100_f64_cudagraph"]["sync_and_scalar_calls"] == 2

    report = (VAL_DIR / "V0_7_1_REMEDIATION_REPORT.md").read_text(encoding="utf-8")
    assert "ParamMatched_MLP_10p" in report
    assert "A5_Combined_A1_A3" in report
    assert "UAN_STP_AdEx" in report
    assert "198.4x" in report
