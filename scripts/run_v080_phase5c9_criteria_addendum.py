"""Phase 5C.9 additive criteria addendum, version 1.

Recomputes diagnostic verdicts from the committed per-seed 5C.9 JSON only.
Does not modify gates, earlier artifacts, mechanisms, or run simulations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "docs/validation"
SRC = VAL / "V0_8_0_PHASE5C9_WP3B_THREE_DECODER.json"
JSON_OUT = VAL / "V0_8_0_PHASE5C9_CRITERIA_ADDENDUM.json"
MD_OUT = VAL / "V0_8_0_PHASE5C9_CRITERIA_ADDENDUM.md"
REF_OUT = VAL / "V0_8_0_PHASE5C9_CRITERIA_SOURCES.json"
MANIFEST_OUT = VAL / "V0_8_0_PHASE5C9_CRITERIA_ADDENDUM_SHA256_MANIFEST.json"

ALPHA = 0.05  # conventional test-level probability, not an accuracy margin
N_TEST = 40   # held-out Task A trials per seed, balanced binary classes
CHANCE = 0.5
FIELDS = {
    "pre": "a_frozen_on_pre_B_test",
    "frozen_i": "a_i_frozen_decoder_frozen_pre_B_normalization_on_post_B",
    "frozen_ii": "a_ii_frozen_decoder_on_post_B_live_normalized",
    "refit": "b_refit_post_B_on_post_B_test",
    "online": "c_online_on_post_B_test",
    "online_pre": "c_online_on_pre_B_test",
}
CONTRASTS = {
    "frozen_i_minus_pre": ("frozen_i", "pre"),
    "frozen_ii_minus_pre": ("frozen_ii", "pre"),
    "refit_minus_pre": ("refit", "pre"),
    "frozen_i_minus_frozen_ii": ("frozen_i", "frozen_ii"),
    "refit_minus_frozen_i": ("refit", "frozen_i"),
    "refit_minus_online": ("refit", "online"),
}
EXPLANATIONS = ("scaling_change", "representation_reorganization", "readout_learning_failure")


def rnd(x: float) -> float:
    return round(float(x), 6)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def paired(v: Any) -> Dict[str, Any]:
    v = np.asarray(v, dtype=float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    if se == 0:
        p = 1.0 if abs(m) < 1e-12 else 0.0
    else:
        p = float(2 * stats.t.sf(abs(m / se), n - 1))
    h95 = float(stats.t.ppf(1 - ALPHA / 2, n - 1) * se)
    h90 = float(stats.t.ppf(1 - ALPHA, n - 1) * se)
    if np.all(np.abs(v) < 1e-12):
        wil = 1.0
    else:
        wil = float(stats.wilcoxon(v, alternative="two-sided", zero_method="wilcox", method="approx").pvalue)
    return {
        "n_seeds": n,
        "mean": rnd(m),
        "between_seed_sd": rnd(sd),
        "ci95": [rnd(m - h95), rnd(m + h95)],
        "ci90": [rnd(m - h90), rnd(m + h90)],
        "p_two_sided": round(p, 10),
        "p_wilcoxon": round(wil, 10),
        "n_positive_seeds": int(np.sum(v > 1e-12)),
        "n_negative_seeds": int(np.sum(v < -1e-12)),
    }


def holm(ps: Dict[str, float]) -> Dict[str, float]:
    order = sorted(ps, key=lambda k: ps[k])
    out: Dict[str, float] = {}
    running = 0.0
    m = len(order)
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = round(running, 10)
    return out


def direction(t: Dict[str, Any], adjusted: bool = False) -> int:
    p = t["p_two_sided"]
    if p < ALPHA and abs(t["mean"]) > 1e-12:
        return 1 if t["mean"] > 0 else -1
    return 0


def verdicts(tests: Dict[str, Any], chance: Dict[str, Any], adjusted: bool = False) -> Dict[str, str]:
    d = lambda k: direction(tests[k], adjusted)
    informative = {k: direction(chance[k]) > 0 for k in chance}
    scaling = d("frozen_i_minus_frozen_ii") > 0 and informative["frozen_i"]
    reorg = (
        d("frozen_i_minus_pre") < 0
        and d("refit_minus_frozen_i") > 0
        and informative["refit"]
    )
    underuse = d("refit_minus_online") > 0 and informative["refit"]
    return {
        k: "supported" if ok else "not supported"
        for k, ok in zip(EXPLANATIONS, (scaling, reorg, underuse))
    }


def array_data(records: List[Dict[str, Any]], stage: str) -> Dict[str, np.ndarray]:
    out = {}
    for k, f in FIELDS.items():
        vals: List[float] = []
        for r in records:
            s = r["stages"][stage]
            if s.get("status") != "complete":
                raise ValueError(f"Incomplete stage {stage}")
            vals.extend(float(x) for x in s[f]["per_seed"])
        out[k] = np.asarray(vals, dtype=float)
    return out


def summarize(records: List[Dict[str, Any]], stage: str = "stage8a_readout_features") -> Dict[str, Any]:
    a = array_data(records, stage)
    n = len(a["pre"])
    tests = {k: paired(a[x] - a[y]) for k, (x, y) in CONTRASTS.items()}
    chance = {k: paired(a[k] - CHANCE) for k in ("pre", "frozen_i", "frozen_ii", "refit")}
    p = a["pre"]
    # Sampling SD of a difference of two independent accuracies at the pre-B reference.
    margin = math.sqrt(2.0 * float(np.mean(p * (1.0 - p))) / (n * N_TEST))
    recovery = {}
    for name, contrast in (("frozen_i", "frozen_i_minus_pre"), ("frozen_ii", "frozen_ii_minus_pre"), ("refit", "refit_minus_pre")):
        t = tests[contrast]
        above = direction(chance[name]) > 0
        loss = direction(t) < 0
        strict = bool(above and t["ci90"][0] > -margin)
        if not above:
            status = "not above chance"
        elif loss:
            status = "above chance, loss versus pre-B detected"
        elif strict:
            status = "recovered within test-sampling resolution"
        else:
            status = "consistent with recovery; no loss detected"
        recovery[name] = {
            "mean": rnd(a[name].mean()),
            "above_chance": bool(above),
            "loss_detected": bool(loss),
            "noninferior_within_sampling_resolution": strict,
            "status": status,
        }
    return {
        "seeds": [int(s) for r in records for s in r["seeds"]],
        "n_seeds": n,
        "heldout_trials": n * N_TEST,
        "means": {k: rnd(v.mean()) for k, v in a.items()},
        "sampling_resolution": rnd(margin),
        "tests": tests,
        "above_chance_tests": chance,
        "decoder_recovery": recovery,
        "behavioral_retention_change": paired(a["online"] - a["online_pre"]),
    }


def verdict_assessment(s: Dict[str, Any], adjusted: bool = False) -> Dict[str, Any]:
    t, ch = s["tests"], s["above_chance_tests"]
    base = verdicts(t, ch, adjusted)
    m = s["sampling_resolution"]
    # Oriented contrasts: positive values favor the explanation.
    required = {
        "scaling_change": [("frozen_i_minus_frozen_ii", 1)],
        "representation_reorganization": [("frozen_i_minus_pre", -1), ("refit_minus_frozen_i", 1)],
        "readout_learning_failure": [("refit_minus_online", 1)],
    }
    out = {}
    for e in EXPLANATIONS:
        why = []
        if base[e] == "supported":
            status = "supported"
            why.append("all required contrasts detected")
            if e == "scaling_change" and direction(t["frozen_i_minus_pre"]) < 0:
                why.append("partial restoration: frozen normalization remains below the pre-B reference")
        elif adjusted:
            status = "not supported"
            why.append("required pattern not detected after Holm correction; sensitivity analysis only")
        else:
            for k, sign in required[e]:
                if direction(t[k]) == -sign:
                    why.append(f"{k} is significant in the opposite direction")
                upper = t[k]["ci90"][1] if sign > 0 else -t[k]["ci90"][0]
                if upper < m:
                    why.append(f"favorable direction of {k} is bounded below the test-sampling resolution")
            if why:
                status = "not supported"
            else:
                status = "inconclusive"
                why.append("data establish neither the required pattern nor evidence against it")
        out[e] = {"status": status, "basis": why}
    return out


def finalize(s: Dict[str, Any]) -> None:
    s["verdict_details"] = verdict_assessment(s)
    s["verdicts"] = {e: v["status"] for e, v in s["verdict_details"].items()}
    s["detection_only_verdicts"] = verdicts(s["tests"], s["above_chance_tests"])

def binomial_above(acc: float) -> Dict[str, Any]:
    k = int(round(acc * N_TEST))
    p = float(stats.binom.sf(k - 1, N_TEST, CHANCE))
    return {"correct": k, "n": N_TEST, "p_one_sided": rnd(p), "above_chance": bool(p < ALPHA)}


def seed_difference(x: float, y: float) -> Dict[str, Any]:
    # Conservative independent-error approximation; committed JSON stores accuracies, not paired trial disagreements.
    # Use add-half estimates only for the variance so zero/one accuracies do not produce zero variance.
    px = (x * N_TEST + 0.5) / (N_TEST + 1.0)
    py = (y * N_TEST + 0.5) / (N_TEST + 1.0)
    se = math.sqrt((px * (1 - px) + py * (1 - py)) / N_TEST)
    diff = x - y
    # Continuity correction of one accuracy step shared across the two measurements.
    corrected = max(0.0, abs(diff) - 1.0 / N_TEST)
    p = float(2 * stats.norm.sf(corrected / se))
    return {"difference": rnd(diff), "approx_se": rnd(se), "approx_p_two_sided": rnd(p),
            "detected": bool(p < ALPHA)}


def per_seed_flags(rec: Dict[str, Any], stage: str) -> List[Dict[str, Any]]:
    a = array_data([rec], stage)
    old = rec["stages"][stage].get("per_seed_interpretation_flags", [])
    out = []
    for j, seed in enumerate(rec["seeds"]):
        pre, fi, fii, b, c = (float(a[k][j]) for k in ("pre", "frozen_i", "frozen_ii", "refit", "online"))
        ch = {k: binomial_above(float(a[k][j])) for k in ("pre", "frozen_i", "frozen_ii", "refit")}
        dd = {
            "frozen_i_minus_pre": seed_difference(fi, pre),
            "refit_minus_pre": seed_difference(b, pre),
            "frozen_i_minus_frozen_ii": seed_difference(fi, fii),
            "refit_minus_frozen_i": seed_difference(b, fi),
            "refit_minus_online": seed_difference(b, c),
        }
        pos = lambda k: dd[k]["detected"] and dd[k]["difference"] > 0
        neg = lambda k: dd[k]["detected"] and dd[k]["difference"] < 0
        flags = {
            "original_mapping_consistent_with_preserved": ch["frozen_i"]["above_chance"] and not neg("frozen_i_minus_pre"),
            "normalization_contribution": ch["frozen_i"]["above_chance"] and pos("frozen_i_minus_frozen_ii"),
            "recoverable_only_after_refit": neg("frozen_i_minus_pre") and pos("refit_minus_frozen_i") and ch["refit"]["above_chance"],
            "online_underuse": pos("refit_minus_online") and ch["refit"]["above_chance"],
            "neither_decoder_above_chance": not ch["frozen_i"]["above_chance"] and not ch["refit"]["above_chance"],
        }
        cohort_deviation = {}
        for k, (x, y) in CONTRASTS.items():
            v = a[x] - a[y]
            rest = np.delete(v, j)
            center = float(rest.mean())
            sd = float(rest.std(ddof=1))
            half = float(stats.t.ppf(1 - ALPHA / 2, len(rest) - 1) * sd * math.sqrt(1 + 1 / len(rest)))
            cohort_deviation[k] = {
                "value": rnd(v[j]),
                "leave_one_out_prediction95": [rnd(center - half), rnd(center + half)],
                "outside": bool(abs(float(v[j]) - center) > half + 1e-12),
            }
        out.append({
            "seed": int(seed),
            "cohort_deviation": cohort_deviation,
            "above_chance": ch,
            "differences": dd,
            "replacement_flags": {k: bool(v) for k, v in flags.items()},
            "original_0p05_flags_preserved": old[j] if j < len(old) else None,
        })
    return out


REQUIRED = {
    "scaling_change": [("frozen_i_minus_frozen_ii", 1)],
    "representation_reorganization": [("frozen_i_minus_pre", -1), ("refit_minus_frozen_i", 1)],
    "readout_learning_failure": [("refit_minus_online", 1)],
}
RECOVERY_CONTRASTS = {
    "frozen_i": "frozen_i_minus_pre",
    "frozen_ii": "frozen_ii_minus_pre",
    "refit": "refit_minus_pre",
}


def explanation_p(s: Dict[str, Any], e: str) -> float:
    # Intersection-union test: every required component must hold.
    values = []
    for k, sign in REQUIRED[e]:
        x = s["tests"][k]
        values.append(x["p_two_sided"] if x["mean"] * sign > 1e-12 else 1.0)
    decoder = "frozen_i" if e == "scaling_change" else "refit"
    x = s["above_chance_tests"][decoder]
    values.append(x["p_two_sided"] if x["mean"] > 1e-12 else 1.0)
    return max(values)


def simultaneous_half(x: Dict[str, Any], family_size: int) -> float:
    n = x["n_seeds"]
    return float(stats.t.ppf(1 - ALPHA / family_size, n - 1) * x["between_seed_sd"] / math.sqrt(n))


def recovery_state(mean: float, above: bool, loss: bool, strict: bool) -> str:
    if not above:
        return "not above chance"
    if loss:
        return "above chance, loss versus pre-B detected"
    if strict:
        return "recovered within test-sampling resolution"
    return "consistent with recovery; no loss detected"


def apply_families(group: Dict[str, Dict[str, Any]], family: str) -> None:
    ps = {}
    recovery_ps = {}
    for n, s in group.items():
        assert len(s["seeds"]) == len(set(s["seeds"])) == s["n_seeds"]
        finalize(s)
        for e in EXPLANATIONS:
            ps[n + "|" + e] = explanation_p(s, e)
        for dec, k in RECOVERY_CONTRASTS.items():
            recovery_ps[n + "|" + dec + "|chance"] = s["above_chance_tests"][dec]["p_two_sided"]
            recovery_ps[n + "|" + dec + "|change"] = s["tests"][k]["p_two_sided"]
    if not ps:
        return
    adj = holm(ps)
    radj = holm(recovery_ps)
    negative_family_size = len(group) * sum(len(v) for v in REQUIRED.values())
    recovery_bound_size = len(group) * len(RECOVERY_CONTRASTS)
    for n, s in group.items():
        s["analysis_unit"] = "seed"
        s["uncorrected_verdicts"] = dict(s["verdicts"])
        s["uncorrected_verdict_details"] = dict(s["verdict_details"])
        s["uncorrected_decoder_recovery"] = {k: dict(v) for k, v in s["decoder_recovery"].items()}
        s["explanation_tests"] = {}
        corrected = {}
        for e in EXPLANATIONS:
            key = n + "|" + e
            s["explanation_tests"][e] = {
                "p_intersection_union": ps[key],
                "p_holm": adj[key],
                "family": family,
                "family_size": len(ps),
            }
            why = []
            if adj[key] < ALPHA:
                status = "supported"
                why.append("all required components detected after Holm correction")
            else:
                for k, sign in REQUIRED[e]:
                    x = s["tests"][k]
                    upper = sign * x["mean"] + simultaneous_half(x, negative_family_size)
                    if upper < s["sampling_resolution"]:
                        why.append(f"simultaneous upper bound for favorable {k} is below the test-sampling resolution")
                    elif upper < 0:
                        why.append(f"simultaneous bound for {k} is in the opposite direction")
                if why:
                    status = "not supported"
                else:
                    status = "inconclusive"
                    why.append("data establish neither the required pattern after correction nor corrected evidence against it")
            corrected[e] = {"status": status, "basis": why}
        recovered = {}
        for dec, k in RECOVERY_CONTRASTS.items():
            x = s["tests"][k]
            ch = s["above_chance_tests"][dec]
            pc = radj[n + "|" + dec + "|chance"]
            px = radj[n + "|" + dec + "|change"]
            above = bool(pc < ALPHA and ch["mean"] > 0)
            loss = bool(px < ALPHA and x["mean"] < 0)
            lower = x["mean"] - simultaneous_half(x, recovery_bound_size)
            strict = bool(above and lower > -s["sampling_resolution"])
            recovered[dec] = {
                "mean": s["means"][dec],
                "above_chance": above,
                "loss_detected": loss,
                "noninferior_within_sampling_resolution": strict,
                "status": recovery_state(s["means"][dec], above, loss, strict),
                "p_above_chance_holm": pc,
                "p_change_holm": px,
                "family_size": len(recovery_ps),
                "simultaneous_lower_bound_change": rnd(lower),
            }
        for dec in RECOVERY_CONTRASTS:
            if dec == "frozen_i" and corrected["scaling_change"]["status"] == "supported" and recovered[dec]["loss_detected"]:
                corrected["scaling_change"]["basis"].append("partial restoration: frozen normalization remains below the pre-B reference")
        s["corrected_verdict_details"] = corrected
        s["corrected_verdicts"] = {e: corrected[e]["status"] for e in EXPLANATIONS}
        s["corrected_decoder_recovery"] = recovered
        s["primary_verdict_basis"] = "holm_corrected"
        s["verdicts"] = dict(s["corrected_verdicts"])
        s["verdict_details"] = dict(corrected)
        s["decoder_recovery"] = {k: dict(v) for k, v in recovered.items()}


def analyze(d: Dict[str, Any]) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for co in ("primary", "replication"):
        for c, rec in d["cohorts"][co].items():
            assert rec["status"] == "complete"
            assert set(rec["seeds"]).isdisjoint(range(901, 911))
            for stage in rec["stages"]:
                for vals in array_data([rec], stage).values():
                    if not np.all(np.abs(vals * N_TEST - np.round(vals * N_TEST)) < 1e-3):
                        raise ValueError(f"Accuracy is incompatible with {N_TEST} held-out trials: {stage}")
            s = summarize([rec])
            previous = rec["explanation_diagnosis"]
            s["previous_verdicts"] = {e: previous[e]["status"] for e in EXPLANATIONS}
            s["inner_stage_sensitivity"] = {}
            for stage, st in rec["stages"].items():
                if stage == "stage8a_readout_features":
                    continue
                inner = summarize([rec], stage)
                finalize(inner)
                s["inner_stage_sensitivity"][stage] = {
                    "decoder_recovery": inner["decoder_recovery"],
                    "tests": {k: inner["tests"][k] for k in ("frozen_i_minus_pre", "refit_minus_pre", "refit_minus_frozen_i", "refit_minus_online")},
                }
            s["per_seed"] = per_seed_flags(rec, "stage8a_readout_features")
            results[f"{co}/{c}"] = s

    apply_families(results, "condition_cohort_verdicts")
    for name, s in results.items():
        s["changes_vs_previous"] = {
            e: {"previous": s["previous_verdicts"][e], "new": s["verdicts"][e]}
            for e in EXPLANATIONS
            if s["previous_verdicts"][e] != s["verdicts"][e]
        }
        s["uncorrected_changes_vs_previous"] = {
            e: {"previous": s["previous_verdicts"][e], "new": s["uncorrected_verdicts"][e]}
            for e in EXPLANATIONS
            if s["previous_verdicts"][e] != s["uncorrected_verdicts"][e]
        }

    pooled: Dict[str, Any] = {}
    for c in d["cohorts"]["primary"]:
        r1, r2 = d["cohorts"]["primary"][c], d["cohorts"]["replication"][c]
        assert set(r1["seeds"]).isdisjoint(r2["seeds"])
        a1, a2 = array_data([r1], "stage8a_readout_features"), array_data([r2], "stage8a_readout_features")
        hetero = {}
        for k, (x, y) in CONTRASTS.items():
            v1, v2 = a1[x] - a1[y], a2[x] - a2[y]
            p = float(stats.ttest_ind(v1, v2, equal_var=False).pvalue)
            if math.isnan(p):
                p = 1.0
            hetero[k] = {"primary_minus_replication": rnd(v1.mean() - v2.mean()), "welch_p_two_sided": round(p, 10)}
        adj = holm({k: v["welch_p_two_sided"] for k, v in hetero.items()})
        for k in hetero:
            hetero[k]["p_holm"] = adj[k]
        justified = all(v >= ALPHA for v in adj.values())
        pooled[c] = {"pooling_justified": bool(justified), "cohort_heterogeneity": hetero}
        if justified:
            s = summarize([r1, r2])
            pooled[c]["result"] = s
    apply_families({c: v["result"] for c, v in pooled.items() if "result" in v}, "pooled_condition_verdicts")
    return {"condition_cohorts": results, "pooled": pooled}

CRITERIA = {
    "unit_of_analysis": "The seed is the independent unit, analogous to an animal. Decoders are paired within seed because they use identical held-out examples. Two-sided paired Student t tests across seeds; p < 0.05. Cohort chance comparisons use a t test of seed accuracy minus 0.5.",
    "decoder_recovery": "Graded: (1) retains information if above chance; (2) consistent with recovery if above chance and no significant loss versus the same condition's pre-B reference; (3) partial retention if above chance but significantly below pre-B; (4) no information detected if not above chance. Separately report strict noninferiority to pre-B within the test-sampling resolution.",
    "scaling_change": "Supported if frozen decoder with frozen pre-B normalization is significantly better than the same decoder with live normalization, and the frozen-normalization decoder is above chance.",
    "representation_reorganization": "Supported if frozen decoder with frozen normalization is significantly below its pre-B reference, the refit is significantly better than that frozen decoder, and the refit is above chance.",
    "readout_learning_failure": "Readout underuse is supported if the held-out refit is significantly better than the online readout and the refit is above chance. Independent of behavioral retention change.",
    "negative_and_inconclusive": "If the required pattern is not detected: 'not supported' when a required contrast is significant in the opposite direction or its favorable 90% bound lies below the test-sampling resolution; otherwise 'inconclusive'. Inconclusive is a property of the existing data, not an undecided criterion.",
    "sampling_resolution": "sqrt(2 * mean over seeds of p_pre*(1-p_pre) / (n_seeds*40)); one standard error under an independent-binomial working model evaluated at the pre-B reference. Engineering measurement-resolution bound, not a biological equivalence margin.",
    "per_seed": "Replace descriptive 0.05 accuracy-margin flags in this addendum. Use exact one-sided binomial tests against chance and continuity-corrected normal approximations for within-seed accuracy differences; additionally flag leave-one-out 95% prediction-interval deviations across seeds. Preserve historical flags and retain every seed.",
    "pooling": "Pool primary and replication only within the same condition: disjoint seeds, identical protocol. For each of the 20 unique seeds, compute the paired decoder differences; run one-sample t tests on those 20 seed-level differences (19 degrees of freedom), giving each seed equal weight. The 800 test examples are not treated as 800 independent observations. Report Welch tests across cohorts; do not pool if any of six contrasts differs at Holm-adjusted p < 0.05. Never pool different conditions, which reuse seeds.",
    "multiplicity": "Primary reported verdicts are Holm-corrected at family-wise alpha 0.05. Each explanation is an intersection-union test: its p-value is the largest p-value among its required directional components, with a component in the wrong direction contributing 1. The cohort family contains all 36 explanation verdicts (12 condition-cohorts x 3 explanations). Pooled verdicts form a separate family of up to 18 (6 conditions x 3 explanations). Uncorrected verdicts use the same criteria at nominal p < 0.05 and are reported alongside as exploratory diagnostics. Decoder recovery has separate Holm families: 3 decoders x 2 tests (above chance and change from pre-B) x 12 condition-cohorts = 72, and 36 for pooled conditions.",
}


def short_name(name: str) -> str:
    return name.replace("_nmdaOff_learned", "").replace("/", ": ").replace("P3H_", "P3-H ").replace("P2_", "P2 ").replace("P3_", "P3 ")


def fmt_delta(t: Dict[str, Any]) -> str:
    return f'{t["mean"]:+.4f} [{t["ci95"][0]:+.4f}, {t["ci95"][1]:+.4f}]'


def all_results(o: Dict[str, Any]):
    for n, s in o["condition_cohorts"].items():
        yield n, s
    for n, v in o["pooled"].items():
        if "result" in v:
            yield "pooled/" + n, v["result"]


def render(o: Dict[str, Any]) -> str:
    refs = o["source_index"]
    def cite(*keys: str) -> str:
        return "(" + "; ".join(refs[k] for k in keys) + ")"
    L = []
    add = L.append
    add("# Phase 5C.9 criteria addendum, version 1")
    add("")
    add("Additive diagnostic addendum to the Phase 5C.9 report. It uses only the existing per-seed results. Gates 1–6, ledger rules, earlier results, and earlier records are unchanged. No neuron, synapse, or readout mechanism was changed and no new simulation was run. Confirmation seeds 901–910 remain untouched.")
    add("")
    add("These are diagnostic interpretations, not proof of a biological mechanism. The three explanations can overlap. Behavioral retention, internal representation preservation, and retrieval remain separate, as do diagnostic decoders and online behavior. The 5C.7 minimal_na+NMDA configuration remains a hybrid engineering configuration, not a validated human synapse.")
    add("")
    add("## What the literature establishes")
    add("")
    add("The reviewed neuroscience studies do not define one universal accuracy cutoff for decoder recovery or readout underuse. They measure stability and decoding as continuous quantities and compare them with chance or shuffled controls and with within-session or baseline performance. This addendum therefore reports three complementary options and applies a graded description; no new fixed biological cutoff is asserted.")
    add("")
    add("| Option | Meaning | Evidence | Use here |")
    add("|---|---|---|---|")
    add(f'| Above chance | The decoder retains information relative to chance or shuffled labels. | {cite("driscoll","ziv","rule20","schoonover","combrisson")} | Necessary, not sufficient, for recovery. |')
    add(f'| Baseline comparison | Compare the decoder with performance before the change or within the reference session. | {cite("driscoll","ziv","marks","deitch","schoonover")} | Applied graded criterion, using paired tests across seeds. |')
    add(f'| Strict noninferiority | Establish that any loss versus the reference is smaller than a stated margin. | {cite("lakens")}; neuroscience studies reviewed here do not supply a common margin. | Reported as sensitivity only. |')
    add("")
    add("## Data and statistical unit")
    add("")
    add("Task A has **40 identical held-out test examples per seed**, balanced 20/20, after fitting diagnostic decoders on 60 training examples. A cohort has 10 seeds and 400 examples; pooling has 20 seeds and 800 examples. The nominal chance accuracy is 0.5. The binomial standard error at chance is 0.0791 for one seed (one example = 0.025 accuracy), 0.025 for 400 examples, and 0.0177 for 800 examples if those examples were treated as independent. At least 26/40 correct answers are needed for a single seed to exceed chance by an exact one-sided binomial test at 0.05.")
    add("")
    add(f'The independent analysis unit is the seed, the analogue of an animal, because the 40 examples within a seed are nested observations {cite("aarts")}. Every decoder comparison is paired by seed. The observed between-seed variability includes the variability associated with sampling test examples. Cohort-level above-chance tests compare the seed accuracies with 0.5 using a two-sided one-sample t test. The conventional significance level 0.05 is a probability threshold; it is unrelated to the earlier descriptive accuracy margin of 0.05.')
    add("")
    add("## Primary and secondary verdicts: multiple comparisons")
    add("")
    add("**The primary reported verdict is the Holm-corrected verdict.** " + CRITERIA["multiplicity"])
    add("")
    add(f'Deitch et al. used Holm–Bonferroni correction for comparisons across visual areas and repeated stimuli; Kafashan et al. also used a Bonferroni correction for multiple comparisons {cite("deitch","kafashan")}. This addendum evaluates 36 explanations across six conditions and two cohorts, and its criteria were formulated after the original 5C.9 results were recorded. Holm correction controls the probability of any false positive within a family, is valid under arbitrary dependence among tests, and is no less powerful than the single-step Bonferroni procedure. Arbitrary dependence matters here because the same seeds are reused across conditions and the same decoders enter several contrasts.')
    add("")
    add("Each explanation requires all of its component tests to succeed. Using the maximum component p-value is a valid intersection-union test and avoids correcting repeatedly within one conjunction. Correcting the 36 reported explanation verdicts as one family matches the set of cohort-level claims. Pooled results are secondary analyses of the same seeds and are corrected within their own family; error control is stated within each family, not jointly across cohort and pooled families.")
    add("")
    add("Uncorrected verdicts are fully reported as exploratory diagnostics, consistent with the nominal 95% intervals in the original 5C.9 report. They retain more sensitivity but allow more false positives. The JSON also reports uncorrected Wilcoxon signed-rank tests. Per-seed flags and inner-stage analyses remain descriptive.")
    add("")
    add("## 1. Decoder recovery")
    add("")
    add(f'**Direct evidence.** Ziv et al. compared time-lapse and same-day hippocampal decoders with shuffled activity; time-lapse decoding remained informative even as place-coding subsets changed. Driscoll et al. used shuffled labels to establish significant decoding and followed changes across days. Schoonover et al. described fixed-classifier decline as a trajectory toward chance. Marks & Goard normalized between-session change by within-session stability {cite("ziv","driscoll","schoonover","marks","deitch")}. Fixed decoders can retain useful task information despite changing neural activity {cite("rule19","rule20")}.')
    add("")
    add("**Engineering extrapolation applied here.** For both the frozen pre-B decoder under frozen pre-B normalization and the post-B refit, report the following relative to the pre-B decoder reference:")
    add("")
    for x in [
        "**No information detected:** the decoder is not significantly above chance.",
        "**Partial retention:** the decoder is above chance but significantly below the pre-B reference.",
        "**Consistent with recovery:** the decoder is above chance and no significant loss versus pre-B is detected. This is not proof of equality.",
        "**Recovered within test-sampling resolution:** also above chance, and the lower 90% confidence bound of decoder minus pre-B is greater than minus the sampling resolution.",
    ]:
        add("- " + x)
    add("")
    add("The category consistent with recovery does not demonstrate full restoration. The separate refit-minus-frozen contrast asks whether a new mapping improves decoding.")
    add("")
    add("- **Scaling:** supported if frozen pre-B normalization significantly improves the frozen decoder over live normalization, and the decoder under frozen normalization is above chance. If it remains significantly below pre-B, the restoration is marked partial.")
    add("- **Reorganization:** supported if the frozen decoder under frozen normalization is significantly below pre-B, the refit significantly improves on that frozen decoder, and the refit is above chance.")
    add("")
    add("The normalization analysis applies to stage8a readout features. The recovery categories above are applied separately with uncorrected and corrected tests. Inner-stage results are included in the JSON as uncorrected descriptive sensitivity analyses.")
    add("")
    add("## 2. Readout underuse")
    add("")
    add(f'**Direct evidence.** Britten et al. compared neural and behavioral sensitivity in the same animals and on the same trials and found most MT neurons similar to the animals\' sensitivity. Stringer et al. decoded orientation with a neural threshold near 0.34 degrees, nearly 100 times smaller than reported behavioral thresholds; their 75% decoding point defines a discrimination threshold, not a universal underuse cutoff. Encoded information is an upper bound relevant to behavior {cite("kafashan")}, and correlated variability can limit that information {cite("moreno")}. Sources: {cite("britten","stringer")}. None of these studies gives a fixed accuracy difference that defines underuse.')
    add("")
    add("**Engineering extrapolation applied here.** Readout underuse (readout_learning_failure in the original records) is supported when the refit decoder is significantly more accurate than the online readout on the same post-B held-out examples and the refit is above chance. The refit is a supervised diagnostic decoder and can have training advantages over the online readout, so a gap does not prove a specific learning failure. Online post-B minus online pre-B is reported separately as behavioral retention change.")
    add("")
    add("## Negative evidence and test-sampling resolution")
    add("")
    add("If the required pattern is not detected, the verdict is **not supported** only when a required contrast is significant in the opposite direction, or when the favorable one-sided 95% bound (the end of the two-sided 90% interval) for a required contrast is below the sampling resolution. The preceding negative-evidence rule describes the uncorrected verdicts. Corrected negative evidence uses one-sided Bonferroni bounds, because a nominal interval would not control multiple comparisons. The Bonferroni family contains four required contrast positions per group: 48 for 12 condition-cohorts and 24 for six pooled conditions. Otherwise the verdict is **inconclusive**: the existing data do not settle that explanation. Inconclusive no longer means that the criterion itself is undecided.")
    add("")
    add("The sampling resolution is sqrt(2 × mean(p_pre × (1 − p_pre)) / (n_seeds × 40)), where p_pre is each seed's pre-B reference accuracy. It is one standard error for the difference between two accuracies under an independent-binomial working model. Using this measurement scale as a negative-evidence and noninferiority margin is an **engineering extrapolation**. It shrinks as more seeds are added and is not a biological limit. Equivalence claims require an independently justified margin " + cite("lakens") + ". The JSON also gives detection-only verdicts, which label every undetected pattern 'not supported' without implying absence.")
    add("")
    add("## 3. Per-seed flags")
    add("")
    add(f'**Direct evidence.** Driscoll et al. tested individual neurons against shuffled labels, and Driscoll et al., Ziv et al., Rule et al., and Marks & Goard considered variation across animals or reported animal-level results {cite("driscoll","ziv","rule20","marks")}. Small classification samples can exceed nominal chance by accident {cite("combrisson")}.')
    add("")
    add("**Engineering extrapolation applied here.** For this and later diagnostic reporting, replace the descriptive 0.05 per-seed accuracy-margin flags with statistical flags. With 40 examples, a 0.05 margin is only two examples.")
    add("")
    add("- An exact one-sided binomial test determines whether each decoder exceeds chance within a seed.")
    add("- Within-seed differences use a two-sided normal approximation with the sum of two binomial variances, add-half smoothing for the variance estimate only, and a continuity correction of one example. The committed per-seed JSON stores accuracies but not the number of trial-level disagreements, so an exact paired McNemar test cannot be reconstructed from it. This approximation does not model covariance between decoders.")
    add("- Replacement flags mark an original mapping consistent with preservation, a normalization contribution, recovery after refitting, online underuse, and cases where neither diagnostic decoder is above chance.")
    add("- A separate descriptive flag marks a seed whose contrast lies outside the 95% prediction interval estimated from the other seeds of the same condition-cohort.")
    add("")
    add("All per-seed flags are descriptive and are not multiplicity-adjusted across seeds. No seed is excluded and per-seed flags do not determine cohort verdicts. The original flags, code, and records remain intact for reproducibility.")
    add("")
    add("## Pooling")
    add("")
    add(CRITERIA["pooling"] + " A nonsignificant heterogeneity test does not prove that cohorts are identical; the primary justification is the matched protocol and disjoint seed sets. Cohort results remain visible alongside pooled results.")
    add("")
    add("## Verdicts")
    add("")
    add("Order in each verdict cell: scaling / reorganization / readout underuse. The Holm-corrected column is the primary reported verdict. The uncorrected column is exploratory.")
    add("")
    add("| Condition-cohort | Previous | Holm-corrected (primary) | Uncorrected (exploratory) |")
    add("|---|---|---|---|")
    def trip(v):
        return " / ".join(v[e] for e in EXPLANATIONS)
    changes = []
    for n, s in o["condition_cohorts"].items():
        add(f'| {short_name(n)} | {trip(s["previous_verdicts"])} | {trip(s["corrected_verdicts"])} | {trip(s["uncorrected_verdicts"])} |')
        for e in EXPLANATIONS:
            if s["previous_verdicts"][e] != s["verdicts"][e] or s["previous_verdicts"][e] != s["uncorrected_verdicts"][e]:
                changes.append((n,e,{"previous":s["previous_verdicts"][e],"new":s["verdicts"][e],"uncorrected":s["uncorrected_verdicts"][e]}))
    add("")
    add("| Pooled condition (20 seeds) | Pooling | Holm-corrected (primary) | Uncorrected (exploratory) |")
    add("|---|---|---|---|")
    for n,v in o["pooled"].items():
        if "result" in v:
            s=v["result"]
            add(f'| {short_name(n)} | yes | {trip(s["corrected_verdicts"])} | {trip(s["uncorrected_verdicts"])} |')
        else:
            add(f'| {short_name(n)} | no | not pooled | not pooled |')
    add("")
    add("### Explanation-level p-values")
    add("")
    add("Each cell shows the uncorrected intersection-union p-value / the Holm-adjusted p-value.")
    add("")
    add("| Condition-cohort | Scaling | Reorganization | Readout underuse |")
    add("|---|---|---|---|")
    for n,s in all_results(o):
        cells=[]
        for e in EXPLANATIONS:
            x=s["explanation_tests"][e]
            cells.append(f'{x["p_intersection_union"]:.4g} / {x["p_holm"]:.4g}')
        add(f'| {short_name(n)} | ' + " | ".join(cells) + " |")
    add("")
    add("## Decoder and readout measurements")
    add("")
    add("Differences are mean paired accuracy differences with uncorrected 95% t intervals across seeds.")
    add("")
    add("| Condition-cohort | Pre-B | Frozen i | Frozen ii | Refit | Online | Frozen i − pre-B | Refit − pre-B | Refit − online | Sampling resolution |")
    add("|---|---:|---:|---:|---:|---:|---|---|---|---:|")
    for n,s in all_results(o):
        m=s["means"]; t=s["tests"]
        add(f'| {short_name(n)} | {m["pre"]:.4f} | {m["frozen_i"]:.4f} | {m["frozen_ii"]:.4f} | {m["refit"]:.4f} | {m["online"]:.4f} | {fmt_delta(t["frozen_i_minus_pre"])} | {fmt_delta(t["refit_minus_pre"])} | {fmt_delta(t["refit_minus_online"])} | {s["sampling_resolution"]:.4f} |')
    add("")
    add("Decoder recovery below is shown as Holm-corrected (primary) and uncorrected (exploratory). Corrected strict recovery uses simultaneous one-sided Bonferroni bounds across three decoders and 12 condition-cohorts (36 comparisons), or three decoders and six pooled conditions (18 comparisons). Online behavioral change is reported separately with an uncorrected interval.")
    add("")
    add("| Condition-cohort | Frozen decoder, frozen normalization: corrected | Frozen decoder, frozen normalization: uncorrected | Refit decoder: corrected | Refit decoder: uncorrected | Online behavioral change, post-B − pre-B |")
    add("|---|---|---|---|---|---|")
    for n,s in all_results(o):
        r=s["corrected_decoder_recovery"]; u=s["uncorrected_decoder_recovery"]
        add(f'| {short_name(n)} | {r["frozen_i"]["status"]} | {u["frozen_i"]["status"]} | {r["refit"]["status"]} | {u["refit"]["status"]} | {fmt_delta(s["behavioral_retention_change"])} |')
    add("")
    add("## Changes from the previous table")
    add("")
    cs=o["change_summary"]
    add(f'{cs["changed_cohort_verdicts"]} of {cs["total_cohort_verdicts"]} cohort-level verdicts changed under the primary Holm-corrected analysis; {cs["changed_uncorrected_cohort_verdicts"]} of {cs["total_cohort_verdicts"]} changed under the uncorrected analysis.')
    add("")
    add("| Condition-cohort | Explanation | Previous | Holm-corrected (primary) | Uncorrected |")
    add("|---|---|---|---|---|")
    for n,e,c in changes:
        add(f'| {short_name(n)} | {e} | {c["previous"]} | {c["new"]} | {c["uncorrected"]} |')
    add("")
    add("### Replication P3 AdEx scaling")
    add("")
    rp=o["condition_cohorts"]["replication/P3_adex_nmdaOff_learned"]
    pr=o["condition_cohorts"]["primary/P3_adex_nmdaOff_learned"]
    rx=rp["tests"]["frozen_i_minus_frozen_ii"]
    add(f'The original report marked scaling as supported in both P3 AdEx cohorts on the basis of a qualitative interpretation across cohorts: restoring frozen normalization brought the frozen decoder back to approximately its pre-B reference. In replication, the frozen decoder under frozen normalization scored {rp["means"]["frozen_i"]:.4f}, compared with {rp["means"]["pre"]:.4f} before Task B and {rp["means"]["frozen_ii"]:.4f} under live normalization. Thus preservation of the frozen decoder itself remains consistent with the data.')
    add("")
    add(f'The addendum requires a detected paired improvement of frozen normalization over live normalization within that cohort before attributing performance to scaling. In replication this difference is {fmt_delta(rx)}, with between-seed SD {rx["between_seed_sd"]:.4f}; {rx["n_positive_seeds"]} of 10 seeds improved and {rx["n_negative_seeds"]} worsened. The uncorrected p-value is {rx["p_two_sided"]:.4f} (Wilcoxon p = {rx["p_wilcoxon"]:.4f}), and the Holm-adjusted explanation p-value is {rp["explanation_tests"]["scaling_change"]["p_holm"]:.4f}. The primary cohort difference was larger: {fmt_delta(pr["tests"]["frozen_i_minus_frozen_ii"])}. The change from supported to inconclusive is therefore correct under the new criterion and applies even before multiple-comparison correction. It does not show that scaling had no effect.')
    add("")
    pv=o["pooled"].get("P3_adex_nmdaOff_learned",{})
    if "result" in pv:
        psx=pv["result"]
        add(f'Across the 20 pooled seeds, frozen normalization improved accuracy by {fmt_delta(psx["tests"]["frozen_i_minus_frozen_ii"])}; pooled scaling is {psx["corrected_verdicts"]["scaling_change"]} after Holm correction (adjusted p = {psx["explanation_tests"]["scaling_change"]["p_holm"]:.4f}).')
        add("")
    add("## Per-seed flag counts")
    add("")
    add("| Flag | Count | Denominator |")
    add("|---|---:|---:|")
    for k,v in o["per_seed_counts"]["replacement"].items():
        add(f'| Replacement: {k} | {v} | {o["per_seed_counts"]["denominator"]} |')
    add(f'| Replacement: outside at least one between-seed prediction interval | {o["per_seed_counts"]["any_cohort_deviation"]} | {o["per_seed_counts"]["denominator"]} |')
    for k,v in o["per_seed_counts"]["original"].items():
        add(f'| Historical: {k} | {v} | {o["per_seed_counts"]["denominator"]} |')
    add("")
    add("The denominator counts condition-seed observations; the same 20 seeds were used in each of six conditions.")
    add("")
    add("## Recommendation")
    add("")
    add("For explanations that remain inconclusive, an optional future study using additional independent development seeds and/or more held-out examples would increase precision. Saving trial-level paired correctness would allow exact McNemar tests within seeds. Neither is performed here. No intervention or mechanism change follows automatically from this addendum.")
    add("")
    add("## Reproduction")
    add("")
    tick = chr(96)
    add(tick + "python scripts/run_v080_phase5c9_criteria_addendum.py" + tick + " regenerates this addendum, its JSON, and its separate checksum manifest. Add " + tick + "--check" + tick + " to verify that the committed outputs match recomputation. Sources and atomic findings are in " + tick + "docs/validation/V0_8_0_PHASE5C9_CRITERIA_SOURCES.json" + tick + ".")
    add("")
    add("## Sources")
    add("")
    add("All sources were accessed through open pages on 2026-12-31. Access level records what was read.")
    add("")
    for k,r in o["sources"].items():
        ids=f'[doi:{r["doi"]}](https://doi.org/{r["doi"]})'
        if r.get("pmcid"):
            ids+=f', [{r["pmcid"]}](https://pmc.ncbi.nlm.nih.gov/articles/{r["pmcid"]}/)'
        access={"open_full_text":"open full text","open_preprint":"open preprint","abstract_only":"open abstract only"}[r["access"]]
        extra=""
        if r.get("preprint_doi"):
            extra=f'; preprint read: [doi:{r["preprint_doi"]}](https://doi.org/{r["preprint_doi"]})'
        elif r["access"]=="open_full_text" and "arxiv.org" in r["url"]:
            extra=f'; full text read: [arXiv]({r["url"]})'
        add(f'- **{r["citation"]}.** {r["title"]}. *{r["journal"]}*. {ids}. Access: {access}{extra}.')
    add("")
    return "\n".join(L)


def build() -> Dict[str, Any]:
    d=json.loads(SRC.read_text(encoding="utf-8"))
    src=json.loads(REF_OUT.read_text(encoding="utf-8"))
    o={
        "phase":"5C.9",
        "addendum_version":"5C9-criteria-v1",
        "base_commit":"08f043934110535c929df9d08b3263c20d61b626",
        "input":{"path":SRC.relative_to(ROOT).as_posix(),"sha256":sha(SRC)},
        "sources_file":{"path":REF_OUT.relative_to(ROOT).as_posix(),"sha256":sha(REF_OUT)},
        "alpha":ALPHA,
        "heldout_examples_per_seed":N_TEST,
        "chance":CHANCE,
        "criteria":CRITERIA,
        "primary_verdict_basis":"holm_corrected",
        "json_verdict_fields":"verdicts, verdict_details and decoder_recovery equal the corresponding corrected_* fields; uncorrected_* fields contain nominal exploratory results.",
        "gates_1_to_6_changed":False,
        "mechanisms_changed":False,
        "new_runs":0,
        "confirmation_seeds":"901-910 untouched",
        "interpretation":"Diagnostic interpretations, not proof of a biological mechanism.",
    }
    o.update(analyze(d))
    rows=[p for s in o["condition_cohorts"].values() for p in s["per_seed"]]
    o["per_seed_counts"]={
        "denominator":len(rows),
        "replacement":{k:sum(int(p["replacement_flags"][k]) for p in rows) for k in rows[0]["replacement_flags"]},
        "original":{k:sum(int(bool(p["original_0p05_flags_preserved"][k])) for p in rows) for k in rows[0]["original_0p05_flags_preserved"]},
        "any_cohort_deviation":sum(int(any(v["outside"] for v in p["cohort_deviation"].values())) for p in rows),
    }
    o["change_summary"]={
        "total_cohort_verdicts":sum(len(s["verdicts"]) for s in o["condition_cohorts"].values()),
        "changed_cohort_verdicts":sum(len(s["changes_vs_previous"]) for s in o["condition_cohorts"].values()),
        "changed_uncorrected_cohort_verdicts":sum(len(s["uncorrected_changes_vs_previous"]) for s in o["condition_cohorts"].values()),
        "changes_to_primary":"Holm-corrected verdicts compared with the original 5C.9 verdicts",
    }
    o["sources"]=src["sources"]
    o["source_index"]={k:v["citation"] for k,v in src["sources"].items()}
    return o


def encoded(o: Any) -> bytes:
    return (json.dumps(o,indent=2,ensure_ascii=False)+"\n").encode("utf-8")


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    o=build()
    md=render(o)
    compact=dict(o)
    compact.pop("sources")
    compact.pop("source_index")
    outputs={JSON_OUT:encoded(compact),MD_OUT:md.encode("utf-8")}
    files=[REF_OUT,Path(__file__).resolve(),ROOT/"tests/test_phase5c9_criteria_addendum.py"]
    artifacts={}
    for p in [JSON_OUT,MD_OUT]+files:
        b=outputs[p] if p in outputs else p.read_bytes()
        artifacts[p.relative_to(ROOT).as_posix()]={"sha256":hashlib.sha256(b).hexdigest(),"bytes":len(b)}
    outputs[MANIFEST_OUT]=encoded({
        "addendum_version":"5C9-criteria-v1",
        "base_commit":o["base_commit"],
        "input":o["input"],
        "artifact_count":len(artifacts),
        "artifacts":artifacts,
    })
    if args.check:
        bad=[p.name for p,b in outputs.items() if not p.exists() or p.read_bytes()!=b]
        if bad:
            print("Mismatch:",", ".join(bad))
            return 1
        print("Addendum matches recomputation.")
        return 0
    for p,b in outputs.items():
        p.write_bytes(b)
    print("Wrote",", ".join(p.name for p in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
