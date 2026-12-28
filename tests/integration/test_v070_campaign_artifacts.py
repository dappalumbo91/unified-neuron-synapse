"""Deterministic audit tests for v0.7.0 Seven-Capability Campaign artifacts, preflight snapshot, and ledger immutability."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from unified_neuron_synapse.validation.ledger import (
    REQUIRED_LEDGER_FIELDS,
    VALID_DECISIONS,
    load_ledger,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_DIR = REPO_ROOT / "docs" / "validation"
LEDGER_PATH = REPO_ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
SEEDS_10 = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]


def test_v070_preflight_snapshot_and_immutable_artifacts() -> None:
    pre = json.loads((VAL_DIR / "V0_7_0_PREFLIGHT_SNAPSHOT.json").read_text(encoding="utf-8"))
    chk = pre["immutable_artifact_checksums_sha256"]
    for rel in (
        "docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md",
        "manifests/RELEASE_v0.6.1_SHA256.json",
        "configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json",
        "docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json",
        "docs/validation/GATE_A_K2_CALIBRATION_v0.6.1.json",
    ):
        assert sha256_file(REPO_ROOT / rel) == chk[rel], f"Immutable artifact changed: {rel}"

    raw_lines = LEDGER_PATH.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= 35
    assert hashlib.sha256(b"".join(raw_lines[:19])).hexdigest() == chk["manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl_first_19_lines"]
    assert hashlib.sha256(b"".join(raw_lines[:27])).hexdigest() == chk["manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl_first_27_lines"]


def test_v070_ledger_records_schema_and_counts() -> None:
    records = load_ledger(LEDGER_PATH)
    assert len(records) >= 35
    v070 = [r for r in records if r["architecture_version"] == "v0.7.0"]
    assert len(v070) == 8
    ids = {r["experiment_id"] for r in v070}
    for expected_id in (
        "v070_cap1_signal_integration",
        "v070_cap2_selective_processing",
        "v070_cap3_temporal_learning",
        "v070_cap4_adaptation",
        "v070_cap5_associative_learning",
        "v070_cap6_generalization",
        "v070_cap7_stability",
        "v070_runtime_batched_cpu_vs_cuda",
    ):
        assert expected_id in ids
    for r in v070:
        for f in REQUIRED_LEDGER_FIELDS:
            assert f in r
        assert r["decision"] in VALID_DECISIONS


def test_v070_all_seven_capabilities_seeds_and_decisions() -> None:
    d124 = json.loads((VAL_DIR / "V0_7_0_CAPS_1_2_4_RT.json").read_text(encoding="utf-8"))
    cap1 = d124["1_signal_integration"]
    cap2 = d124["2_selective_processing"]
    cap4 = d124["4_adaptation"]
    rt = d124["runtime_benchmark"]
    cap3 = json.loads((VAL_DIR / "V0_7_0_CAP3.json").read_text(encoding="utf-8"))
    cap5 = json.loads((VAL_DIR / "V0_7_0_CAP5.json").read_text(encoding="utf-8"))
    cap6 = json.loads((VAL_DIR / "V0_7_0_CAP6.json").read_text(encoding="utf-8"))
    cap7 = json.loads((VAL_DIR / "V0_7_0_CAP7.json").read_text(encoding="utf-8"))

    for cap in (cap1, cap2, cap3, cap4, cap5, cap6, cap7):
        assert cap["split"]["seeds"] == SEEDS_10
        assert cap["decision"] in VALID_DECISIONS
        if not cap["passed"]:
            assert cap["decision"] != "Retain"

    # Cap 1 & 2 passed preregistered gates
    assert cap1["passed"] is True and cap1["decision"] == "Retain"
    assert cap2["passed"] is True and cap2["decision"] == "Retain"
    # Cap 3, 4, 5, 6, 7 did not meet preregistered Retain gates
    assert cap3["passed"] is False and cap3["decision"] == "Reject"
    assert cap4["passed"] is False and cap4["decision"] == "Reject"
    assert cap5["passed"] is False and cap5["decision"] == "Refine"
    assert cap6["passed"] is False and cap6["decision"] == "Refine"
    assert cap7["passed"] is False and cap7["decision"] == "Reject"

    # Cap 7 rigidity gate: Task 2 acquisition < 0.70 must fail
    assert cap7["regimes"]["partial_conflict"]["conditions"]["UAN_ThreeFactor_STDP"]["acc_t2"]["mean"] < 0.70
    assert cap7["regimes"]["full_reversal"]["conditions"]["UAN_ThreeFactor_STDP"]["acc_t2"]["mean"] < 0.70

    # Energy boundary preserved: CPU energy must remain unmeasured (None)
    for m in rt["cpu"].values():
        assert m["energy_j"] is None


def test_v070_erratum_and_campaign_report_exist() -> None:
    erratum = (VAL_DIR / "ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md").read_text(encoding="utf-8")
    assert "101, 102, 103, 106, 107, 108, 109" in erratum
    report = (VAL_DIR / "V0_7_0_CAMPAIGN_REPORT.md").read_text(encoding="utf-8")
    assert "No general claim of biological equivalence" in report
    assert "plasticity-rigidity deadlock" in report
    assert "previously_observed_diagnostic" in report
