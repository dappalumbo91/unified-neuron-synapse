"""Phase 5C.9 final deliverables: completeness, checksums, retention fields, and ledger."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs/validation"


def _load(name):
    p = VAL / name
    if not p.exists():
        pytest.skip("final 5C.9 deliverable not generated")
    return json.loads(p.read_text(encoding="utf-8"))


def test_phase5c9_final_manifest_checksums():
    m = _load("V0_8_0_PHASE5C9_SHA256_MANIFEST.json")
    assert m["artifact_count"] == len(m["artifacts"])
    for rel, info in m["artifacts"].items():
        p = ROOT / rel
        assert p.exists(), rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], rel
    ledger_bytes = (ROOT / "manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl").read_bytes()
    line = ledger_bytes.splitlines(keepends=True)[65]
    assert line.endswith(b"\n") and not line.endswith(b"\r\n")
    entry = json.loads(line)
    assert entry["experiment_id"] == "V0_8_0_PHASE5C9_READOUT_ATTRIBUTION"
    for rel, digest in entry["artifact_checksums"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


def test_phase5c9_final_capture_and_retention_complete():
    d = _load("V0_8_0_PHASE5C9_WP3B_THREE_DECODER.json")
    if "capture_verification" not in d or not (VAL / "V0_8_0_PHASE5C9_SHA256_MANIFEST.json").exists():
        pytest.skip("final capture not complete")
    ret = _load("V0_8_0_PHASE5C9_RETENTION_FIELDS_PER_SEED.json")
    expected = {"primary": list(range(2871, 2881)), "replication": list(range(2881, 2891))}
    n = 0
    for cohort, seeds in expected.items():
        assert len(d["cohorts"][cohort]) == 6
        for c, rec in d["cohorts"][cohort].items():
            n += 1
            assert rec["status"] == "complete"
            chk = d["capture_verification"][f"{cohort}/{c}"]
            assert chk["all_match"] and chk["heldout_task_a_test_identical_pre_post"]
            assert chk["task_a_train_identical_pre_post"]
            assert ret["cohorts"][cohort][c]["seeds"] == seeds
            for row in ret["cohorts"][cohort][c]["per_seed"]:
                delta = row["absolute_post_transfer_performance"] - row["pre_transfer_performance"]
                assert abs(delta - row["retention_change_from_matched_pre_transfer_baseline"]) < 1e-3
                assert row["online_retrieval_performance"] == row["absolute_post_transfer_performance"]
                gap = row["post_transfer_decodability"] - row["online_retrieval_performance"]
                assert abs(gap - row["readout_underuse_gap"]) < 1e-3
                assert isinstance(row["frozen_decoder_change_frozen_pre_B_normalization_a_i"], float)
    assert n == 12


def test_phase5c9_final_report_framework():
    p = VAL / "V0_8_0_PHASE5C9_ATTRIBUTION_REPORT.md"
    if not p.exists():
        pytest.skip("final report not generated")
    text = p.read_text(encoding="utf-8")
    assert "**Connectivity maintenance: not measured in 5C.9.**" in text
    assert "pending capture" not in text
    assert "post_b_readout_retention_gap" not in text
