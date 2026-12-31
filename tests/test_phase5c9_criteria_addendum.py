"""Additive Phase 5C.9 criteria addendum."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs/validation"


def load_module():
    p = ROOT / "scripts/run_v080_phase5c9_criteria_addendum.py"
    spec = importlib.util.spec_from_file_location("phase5c9_criteria_addendum", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data():
    return json.loads((VAL / "V0_8_0_PHASE5C9_CRITERIA_ADDENDUM.json").read_text(encoding="utf-8"))


def test_addendum_manifest_and_original_input():
    m = json.loads((VAL / "V0_8_0_PHASE5C9_CRITERIA_ADDENDUM_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    assert m["artifact_count"] == len(m["artifacts"])
    for rel, info in m["artifacts"].items():
        b = (ROOT / rel).read_bytes()
        assert hashlib.sha256(b).hexdigest() == info["sha256"], rel
        assert len(b) == info["bytes"], rel
    d = data()
    assert hashlib.sha256((ROOT / d["input"]["path"]).read_bytes()).hexdigest() == d["input"]["sha256"]
    assert not d["gates_1_to_6_changed"] and not d["mechanisms_changed"]
    assert d["new_runs"] == 0


def test_addendum_recomputes_all_condition_cohorts():
    mod = load_module()
    d = data()
    original = json.loads(mod.SRC.read_text(encoding="utf-8"))
    result = mod.analyze(original)
    assert len(d["condition_cohorts"]) == 12
    assert result["condition_cohorts"] == d["condition_cohorts"]
    assert result["pooled"] == d["pooled"]
    for n, s in d["condition_cohorts"].items():
        co, c = n.split("/")
        assert s["n_seeds"] == 10 and s["heldout_trials"] == 400
        assert not set(s["seeds"]) & set(range(901, 911))
        assert s["previous_verdicts"] == {
            e: original["cohorts"][co][c]["explanation_diagnosis"][e]["status"]
            for e in mod.EXPLANATIONS
        }
        assert len(s["per_seed"]) == 10
    for c, v in d["pooled"].items():
        if v["pooling_justified"]:
            assert len(set(v["result"]["seeds"])) == 20
            assert v["result"]["heldout_trials"] == 800


def test_addendum_statistical_definitions():
    mod = load_module()
    assert not mod.binomial_above(25 / 40)["above_chance"]
    assert mod.binomial_above(26 / 40)["above_chance"]
    assert mod.paired([0.0] * 10)["p_two_sided"] == 1.0
    assert mod.direction(mod.paired([0.1, 0.2] * 5)) == 1
    assert mod.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    for s in data()["condition_cohorts"].values():
        t = s["tests"]["refit_minus_online"]
        expected = t["p_two_sided"] < 0.05 and t["mean"] > 0 and mod.direction(s["above_chance_tests"]["refit"]) > 0
        assert (s["uncorrected_verdicts"]["readout_learning_failure"] == "supported") == expected


def test_addendum_sources_ledger_and_line_endings():
    sources = json.loads((VAL / "V0_8_0_PHASE5C9_CRITERIA_SOURCES.json").read_text(encoding="utf-8"))["sources"]
    assert len(sources) == 14
    for s in sources.values():
        assert s["doi"] and s["url"].startswith("https://") and s["findings"]
        for f in s["findings"]:
            assert f["denominator"] and f["locator"]
    lines = (ROOT / "manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl").read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b"".join(lines[:66])).hexdigest() == "ef269864c93616e8ad51057784540fe607a24da9b16307599b7894cb0eafd4fb"
    assert lines[66].endswith(b"\n") and not lines[66].endswith(b"\r\n")
    entry = json.loads(lines[66])
    assert entry["experiment_id"] == "V0_8_0_PHASE5C9_CRITERIA_ADDENDUM_V1"
    assert entry["decision"] == "Refine"
    for rel, digest in entry["artifact_checksums"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest
    for rel in ["scripts/run_v080_phase5c9_criteria_addendum.py", "tests/test_phase5c9_criteria_addendum.py"]:
        b = (ROOT / rel).read_bytes()
        assert b.count(b"\r\n") == b.count(b"\n") > 0
    for p in VAL.glob("V0_8_0_PHASE5C9_CRITERIA*"):
        assert b"\r\n" not in p.read_bytes(), p.name


def test_addendum_corrected_and_uncorrected_verdicts_and_pooled_seed_unit():
    mod = load_module()
    d = data()
    assert d["primary_verdict_basis"] == "holm_corrected"
    groups = [
        (d["condition_cohorts"], 36, 10),
        ({c: v["result"] for c, v in d["pooled"].items() if "result" in v}, None, 20),
    ]
    for group, size, n in groups:
        ps = {c + "|" + e: s["explanation_tests"][e]["p_intersection_union"]
              for c, s in group.items() for e in mod.EXPLANATIONS}
        assert len(ps) == (size if size is not None else 3 * len(group))
        adjusted = mod.holm(ps)
        for c, s in group.items():
            assert s["analysis_unit"] == "seed"
            assert s["n_seeds"] == n == len(set(s["seeds"]))
            assert s["verdicts"] == s["corrected_verdicts"]
            for e in mod.EXPLANATIONS:
                x = s["explanation_tests"][e]
                assert x["family_size"] == len(ps)
                assert x["p_holm"] == adjusted[c + "|" + e]
                assert x["p_holm"] >= x["p_intersection_union"]
                if s["corrected_verdicts"][e] == "supported":
                    assert s["uncorrected_verdicts"][e] == "supported"
                    assert x["p_holm"] < 0.05
            for t in s["tests"].values():
                assert t["n_seeds"] == n
    original = json.loads(mod.SRC.read_text(encoding="utf-8"))
    for c, v in d["pooled"].items():
        if not v["pooling_justified"]:
            continue
        diffs = []
        for co in ("primary", "replication"):
            st = original["cohorts"][co][c]["stages"]["stage8a_readout_features"]
            diffs.extend(a - b for a, b in zip(
                st["b_refit_post_B_on_post_B_test"]["per_seed"],
                st["c_online_on_post_B_test"]["per_seed"]))
        assert v["result"]["tests"]["refit_minus_online"] == mod.paired(diffs)
